"""Bước 3a: Parameter-Matched Standard Attention LoRA Baseline for Objective v8 Comparison.

Attaches standard LoRA (q_proj + o_proj, rank=19 -> 622,592 trainable params, matching
v8-static's 598,080 and v8-recurrent's 614,472 params) to the exact same 4 Global Attention
layers [6, 10, 14, 18] of frozen LFM3-1.7B.

Trains with the EXACT same GRPO algorithm, prompt order (`train-split.jsonl`), reward,
KL beta, and seed as `runs/v8-grpo-killtest-seed42`, then evaluates on:
  1. The exact same 100 holdout problems (OOD pointer d5/d6 + OOD state d5/d6 + BBH holdout)
  2. The exact same 200 zero-shot transfer problems (100 GSM8K + 100 SVAMP)
and computes paired bootstrap 95% CIs directly against `b0`, `v8-static`, and `v8-recurrent`.
"""

import argparse
from contextlib import contextmanager
from functools import wraps
import gc
from pathlib import Path
from statistics import median
import time

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..common import file_hash, read_json, read_rows, write_json, write_rows
from .scoring import render_problem, rollout
from .v8_grpo import (
    MODEL_ID,
    REVISION,
    SAMPLING,
    compute_reward,
    paired_compare,
    summarize_eval,
)
from .v8_scratchpad import V8_DEFAULT_LAYERS
from .v8_transfer import paired_stats

LORA_DEFAULT_RANK = 19  # 4 layers * 2 projs (q, o) * 2 * 19 * 2048 = 622,592 params


class LoRAAdapter(nn.Module):
    """Standard zero-initialized LoRA branch: (x @ A^T) @ B^T * (alpha / r)."""

    def __init__(self, in_features: int, out_features: int, rank: int, alpha: float = None):
        super().__init__()
        self.rank = int(rank)
        self.alpha = float(rank if alpha is None else alpha)
        self.scale = self.alpha / float(self.rank)
        self.lora_a = nn.Linear(in_features, self.rank, bias=False)
        self.lora_b = nn.Linear(self.rank, out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=5 ** 0.5)
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.lora_b(self.lora_a(x.float())) * self.scale
        return out.to(x.dtype)


def _wrap_linear_with_lora(linear_mod, state_box, rank: int, alpha: float):
    original = linear_mod.forward
    lora = LoRAAdapter(linear_mod.in_features, linear_mod.out_features, rank=rank, alpha=alpha).to(linear_mod.weight.device)
    linear_mod.v8_lora = lora

    @wraps(original)
    def forward(x):
        base = original(x)
        if not state_box["enabled"]:
            return base
        return base + linear_mod.v8_lora(x)

    linear_mod.forward = forward


def attach_lora(model, *, layers=None, rank=LORA_DEFAULT_RANK, alpha=None):
    target_layers = list(V8_DEFAULT_LAYERS if layers is None else layers)
    model.requires_grad_(False)
    state_box = {"enabled": True, "layers": target_layers, "rank": int(rank), "alpha": float(rank if alpha is None else alpha)}
    model._v8_lora_state = state_box
    for idx in target_layers:
        attn = model.model.layers[idx].self_attn
        _wrap_linear_with_lora(attn.q_proj, state_box, rank, state_box["alpha"])
        _wrap_linear_with_lora(attn.o_proj, state_box, rank, state_box["alpha"])
    return model


def detach_lora(model):
    state_box = getattr(model, "_v8_lora_state", None)
    layers = state_box["layers"] if state_box else range(len(model.model.layers))
    for idx in layers:
        attn = model.model.layers[idx].self_attn
        for proj_name in ("q_proj", "o_proj"):
            proj = getattr(attn, proj_name, None)
            if proj is not None and hasattr(proj, "v8_lora"):
                if hasattr(proj.forward, "__wrapped__"):
                    proj.forward = proj.forward.__wrapped__
                del proj.v8_lora
    if hasattr(model, "_v8_lora_state"):
        del model._v8_lora_state


@contextmanager
def bypass_lora(model):
    state_box = getattr(model, "_v8_lora_state", None)
    if state_box is None:
        yield
        return
    prev = state_box["enabled"]
    state_box["enabled"] = False
    try:
        yield
    finally:
        state_box["enabled"] = prev


def lora_parameters(model):
    return {name: param for name, param in model.named_parameters() if ".v8_lora." in name}


def save_lora(model, path: Path, metadata=None):
    path.mkdir(parents=True, exist_ok=True)
    weights = path / "lora.safetensors"
    temp = path / ".lora.safetensors.tmp"
    save_file({k: v.detach().cpu() for k, v in lora_parameters(model).items()}, temp)
    temp.replace(weights)
    manifest = {
        **(metadata or {}),
        "lora": {k: v for k, v in model._v8_lora_state.items() if k != "enabled"},
        "num_params": sum(p.numel() for p in lora_parameters(model).values()),
        "weights_sha256": file_hash(weights),
    }
    write_json(path / "manifest.json", manifest)
    return manifest


def seq_logprobs_lora(model, full_ids, prompt_len, *, use_lora: bool):
    if use_lora:
        logits = model(input_ids=full_ids, use_cache=False).logits
    else:
        with torch.no_grad(), bypass_lora(model):
            logits = model(input_ids=full_ids, use_cache=False).logits
    shift_logits = logits[:, prompt_len - 1:-1, :].float()
    shift_labels = full_ids[:, prompt_len:]
    return F.log_softmax(shift_logits, dim=-1).gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)


@torch.inference_mode()
def evaluate_lora(model, tokenizer, rows, *, label: str, cap: int, out_path: Path):
    model.eval()
    if rows:
        _ = rollout(model, tokenizer, rows[0], min(32, cap), sampling=None, copies=1)
    records = []
    t0 = time.perf_counter()
    for idx, row in enumerate(rows, 1):
        res = rollout(model, tokenizer, row, cap, sampling=None, copies=1)[0]
        records.append({
            "id": row["id"],
            "family": row["family"],
            "bucket": row.get("eval_bucket", row["family"]),
            "correct": bool(res["correct"]),
            "thinking_tokens": int(res["thinking_tokens"]),
            "output_tokens": int(res["output_tokens"]),
            "total_completion_tokens": int(res["output_tokens"]),
            "format_status": res["format_status"],
            "stop_reason": res["stop_reason"],
            "seconds": float(res["seconds"]),
        })
        if idx % 25 == 0 or idx == len(rows):
            acc = sum(r["correct"] for r in records) / len(records)
            med = median([r["thinking_tokens"] for r in records])
            print(f"  [eval {label} {idx:3d}/{len(rows)}] acc={acc*100:5.1f}% med_think={med:6.1f} t={time.perf_counter()-t0:.1f}s", flush=True)
    write_rows(out_path, records)
    return records


def main():
    parser = argparse.ArgumentParser(description="Bước 3a: Parameter-Matched Attention LoRA GRPO Baseline")
    parser.add_argument("--v8-source", type=Path, default=Path("runs/v8-grpo-killtest-seed42"))
    parser.add_argument("--transfer-source", type=Path, default=Path("runs/v8-transfer-seed42"))
    parser.add_argument("--data-dir", type=Path, default=Path("runs/latent-pilot-v6/data"))
    parser.add_argument("--output", type=Path, default=Path("runs/v8-lora-baseline-seed42"))
    parser.add_argument("--rank", type=int, default=LORA_DEFAULT_RANK)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--kl-beta", type=float, default=0.02)
    parser.add_argument("--penalty-start", type=int, default=64)
    parser.add_argument("--length-penalty", type=float, default=0.35)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--cap", type=int, default=1024)
    parser.add_argument("--per-family", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    train_rows = read_rows(args.v8_source / "train-split.jsonl")
    holdout_rows = read_rows(args.v8_source / "eval-split.jsonl")
    gsm_rows = read_rows(args.data_dir / "gsm_test.jsonl")[:args.per_family]
    svamp_rows = read_rows(args.data_dir / "svamp.jsonl")[:args.per_family]
    transfer_rows = gsm_rows + svamp_rows

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        code_revision=REVISION,
        trust_remote_code=True,
        attn_implementation="sdpa",
        dtype=torch.bfloat16,
        device_map={"": "cuda"},
    ).eval()

    torch.manual_seed(args.seed)
    attach_lora(model, layers=V8_DEFAULT_LAYERS, rank=args.rank)
    num_params = sum(p.numel() for p in lora_parameters(model).values())
    print(f"=== Training LoRA baseline (layers={V8_DEFAULT_LAYERS}, rank={args.rank}, params={num_params:,}) ===", flush=True)

    optimizer = torch.optim.AdamW(lora_parameters(model).values(), lr=args.lr, weight_decay=0.01)
    torch.cuda.reset_peak_memory_stats()

    logs = []
    t_start = time.perf_counter()
    updates = 0
    mixed_groups = 0

    for step, row in enumerate(train_rows, 1):
        prompt_text = render_problem(tokenizer, row)
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
        prompt_len = int(prompt_ids.shape[1])

        model.eval()
        results = rollout(model, tokenizer, row, args.cap, sampling=SAMPLING, copies=args.group_size, prompt=prompt_text)

        active_penalty = args.length_penalty if step > args.penalty_start else 0.0
        rewards = [compute_reward(r, penalty_weight=active_penalty, cap=args.cap) for r in results]
        r_arr = np.asarray(rewards, dtype=np.float64)
        r_mean, r_std = float(r_arr.mean()), float(r_arr.std())
        correct_cnt = sum(int(r["correct"]) for r in results)
        if 0 < correct_cnt < args.group_size:
            mixed_groups += 1

        step_log = {
            "step": step,
            "id": row["id"],
            "correct": correct_cnt,
            "mean_reward": r_mean,
            "std_reward": r_std,
            "thinking_tokens": [r["thinking_tokens"] for r in results],
            "invalid_thinking": sum(int(r["format_status"] == "invalid_thinking") for r in results),
            "updated": False,
            "kl": 0.0,
            "grad_norm": 0.0,
            "elapsed_sec": time.perf_counter() - t_start,
        }

        if r_std >= 1e-6:
            advantages = [(r - r_mean) / (r_std + 1e-6) for r in rewards]
            optimizer.zero_grad(set_to_none=True)
            total_kl = 0.0
            valid = 0
            for res, adv in zip(results, advantages):
                comp_ids = res["completion_ids"]
                if not comp_ids:
                    continue
                comp_t = torch.tensor([comp_ids], dtype=torch.long, device=model.device)
                full_ids = torch.cat([prompt_ids, comp_t], dim=1)
                ref_lp = seq_logprobs_lora(model, full_ids, prompt_len, use_lora=False)
                pol_lp = seq_logprobs_lora(model, full_ids, prompt_len, use_lora=True)
                diff = (ref_lp - pol_lp).clamp(-20.0, 20.0)
                kl = (torch.exp(diff) - diff - 1.0).mean()
                loss = (-(adv * pol_lp.mean()) + args.kl_beta * kl) / float(args.group_size)
                loss.backward()
                total_kl += float(kl.detach().item()) / float(args.group_size)
                valid += 1
            if valid > 0:
                gnorm = float(torch.nn.utils.clip_grad_norm_(lora_parameters(model).values(), 1.0).item())
                optimizer.step()
                updates += 1
                step_log["updated"] = True
                step_log["kl"] = total_kl
                step_log["grad_norm"] = gnorm

        logs.append(step_log)
        if step % 8 == 0 or step == len(train_rows):
            recent = logs[-8:]
            acc8 = sum(x["correct"] for x in recent) / (len(recent) * args.group_size)
            med_tok = median([t for x in recent for t in x["thinking_tokens"]])
            b_norm = float(np.mean([p.detach().float().norm().item() for n, p in lora_parameters(model).items() if "lora_b" in n]))
            print(
                f"[lora-base {step:3d}/{len(train_rows)}] upd={updates:3d} mixed={mixed_groups:3d} "
                f"acc8={acc8*100:5.1f}% med_tok={med_tok:6.1f} |B|={b_norm:.4f} kl={step_log['kl']:.4f} t={step_log['elapsed_sec']:.1f}s",
                flush=True,
            )

    write_rows(args.output / "train.jsonl", logs)
    save_lora(model, args.output / "checkpoint", {
        "seed": args.seed, "updates": updates, "mixed_groups": mixed_groups,
        "train_seconds": time.perf_counter() - t_start,
        "peak_vram_mib": float(torch.cuda.max_memory_allocated() / (1024 * 1024)),
    })

    print("\n=== Evaluating LoRA baseline on 100 Holdout (OOD + BBH) ===", flush=True)
    holdout_lora = evaluate_lora(model, tokenizer, holdout_rows, label="lora-holdout", cap=args.cap, out_path=args.output / "eval-holdout.jsonl")

    print("\n=== Evaluating LoRA baseline on 200 Zero-Shot Transfer (GSM8K + SVAMP) ===", flush=True)
    transfer_lora = evaluate_lora(model, tokenizer, transfer_rows, label="lora-transfer", cap=args.cap, out_path=args.output / "eval-transfer.jsonl")

    # Load v8 & b0 predictions for direct paired bootstrap comparisons!
    b0_h = read_rows(args.v8_source / "eval-b0.jsonl")
    st_h = read_rows(args.v8_source / "eval-v8-static.jsonl")
    rc_h = read_rows(args.v8_source / "eval-v8-recurrent.jsonl")

    b0_t = read_rows(args.transfer_source / "transfer-b0.jsonl")
    st_t = read_rows(args.transfer_source / "transfer-v8-static.jsonl")
    rc_t = read_rows(args.transfer_source / "transfer-v8-recurrent.jsonl")

    def _transfer_summary(rows):
        n = len(rows)
        nc = sum(r["correct"] for r in rows)
        tot = sum(r["total_completion_tokens"] for r in rows)
        secs = sorted(r["seconds"] for r in rows)
        by_f = {}
        for fam in ("gsm8k", "svamp"):
            sub = [r for r in rows if r["family"] == fam]
            nc_f = sum(r["correct"] for r in sub)
            tot_f = sum(r["total_completion_tokens"] for r in sub)
            s_f = sorted(r["seconds"] for r in sub)
            by_f[fam] = {
                "n": len(sub), "accuracy": nc_f / len(sub), "correct": nc_f,
                "median_thinking_tokens": float(median([r["thinking_tokens"] for r in sub])),
                "median_total_completion_tokens": float(median([r["total_completion_tokens"] for r in sub])),
                "tokens_per_correct": float(tot_f / nc_f) if nc_f else None,
                "p50_seconds": float(np.percentile(s_f, 50)),
                "p95_seconds": float(np.percentile(s_f, 95)),
                "invalid_thinking": sum(r["format_status"] == "invalid_thinking" for r in sub),
                "cap_hits": sum(r["stop_reason"] == "token_cap" for r in sub),
            }
        return {
            "overall": {
                "n": n, "accuracy": nc / n, "correct": nc,
                "median_thinking_tokens": float(median([r["thinking_tokens"] for r in rows])),
                "median_total_completion_tokens": float(median([r["total_completion_tokens"] for r in rows])),
                "tokens_per_correct": float(tot / nc) if nc else None,
                "mean_seconds": float(np.mean(secs)),
                "p50_seconds": float(np.percentile(secs, 50)),
                "p95_seconds": float(np.percentile(secs, 95)),
                "invalid_thinking": sum(r["format_status"] == "invalid_thinking" for r in rows),
                "cap_hits": sum(r["stop_reason"] == "token_cap" for r in rows),
            },
            "by_family": by_f,
        }

    report = {
        "config": {
            "layers": V8_DEFAULT_LAYERS,
            "rank": args.rank,
            "num_params": num_params,
            "lr": args.lr,
            "kl_beta": args.kl_beta,
            "seed": args.seed,
            "train_groups": len(train_rows),
        },
        "train": {
            "updates": updates,
            "mixed_groups": mixed_groups,
            "train_seconds": time.perf_counter() - t_start,
            "peak_vram_mib": float(torch.cuda.max_memory_allocated() / (1024 * 1024)),
        },
        "holdout": {
            "lora": summarize_eval(holdout_lora),
            "paired": {
                "lora_vs_b0": paired_compare(holdout_lora, b0_h, seed=args.seed),
                "v8_static_vs_lora": paired_compare(st_h, holdout_lora, seed=args.seed),
                "v8_recurrent_vs_lora": paired_compare(rc_h, holdout_lora, seed=args.seed),
            },
        },
        "transfer": {
            "lora": _transfer_summary(transfer_lora),
            "paired": {
                "lora_vs_b0": paired_stats(transfer_lora, b0_t, seed=args.seed),
                "v8_static_vs_lora": paired_stats(st_t, transfer_lora, seed=args.seed),
                "v8_recurrent_vs_lora": paired_stats(rc_t, transfer_lora, seed=args.seed),
            },
        },
    }
    write_json(args.output / "report.json", report)
    print("\n=== Bước 3a Complete: LoRA vs v8 ===")
    hl = report["holdout"]["lora"]["overall"]
    tl = report["transfer"]["lora"]["overall"]
    print(f"  Holdout (100):  LoRA acc={hl['accuracy']*100:5.1f}% med_think={hl['median_thinking_tokens']:6.1f} mean_sec={hl['mean_seconds']:.2f}s inv={hl['invalid_thinking']} cap={hl['cap_hits']}")
    print(f"  Transfer (200): LoRA acc={tl['accuracy']*100:5.1f}% med_think={tl['median_thinking_tokens']:6.1f} p50={tl['p50_seconds']:.2f}s inv={tl['invalid_thinking']} cap={tl['cap_hits']}")


if __name__ == "__main__":
    main()
