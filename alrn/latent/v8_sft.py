"""v8 SFT with Auxiliary Intermediate Supervision & 3-Answer Counterfactual Intervention.

Implements Sections 5, 6, 7, and 8 of docs/research/ALRN-LFM3-loop-research.md:
- Trains paired branches on the exact same disjoint manifest and batch order:
  * `v8_t0`: K=8, T=0 (static memory control)
  * `v8_t1`: K=8, T=1 (single prompt-read pass + aux intermediate loss after step 0)
  * `v8_t2`: K=8, T=2 (two sequential prompt-read passes + aux intermediate loss after step 0)
  * `v8_t2_reset`: K=8, T=2 with `reset_before_step=1` (equal-compute reset control)
  * `v8_t2_shuffled`: K=8, T=2 with intermediate labels shuffled within (family, depth)
- Evaluates free generation with full resource metrics (accuracy, total completion tokens,
  thinking tokens, tokens/correct, p50/p95 latency, cap hits, invalid_thinking).
- Runs 3-answer counterfactual slot-swap interventions (self-swap, donor-swap, same-mid-swap,
  random-swap) measuring `ans_a`, `ans_b`, `ans_recomb`, and `other`.
"""

import argparse
from collections import defaultdict
import gc
from pathlib import Path
import random
from statistics import median
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..common import read_rows, write_json, write_rows
from .scoring import render_problem, rollout
from .v8_data import INTERMEDIATE_VOCAB, build_v8_dataset
from .v8_scratchpad import (
    V8_DEFAULT_LAYERS,
    attach_v8,
    clear_v8_cache,
    detach_v8,
    load_v8,
    save_v8,
    v8_gate_stats,
    v8_parameters,
    v8_prompt_context,
    v8_slot_hooks,
)

MODEL_ID = "LiquidAI/LFM3-1.7B"
REVISION = "1da06bec6a819da10b54c67e5c90972b46d81871"

BRANCH_SPECS = {
    "v8_t0": {"num_loops": 0, "reset_before_step": None, "use_aux": False, "shuffle_aux": False},
    "v8_t1": {"num_loops": 1, "reset_before_step": None, "use_aux": True, "shuffle_aux": False},
    "v8_t2": {"num_loops": 2, "reset_before_step": None, "use_aux": True, "shuffle_aux": False},
    "v8_t2_reset": {"num_loops": 2, "reset_before_step": 1, "use_aux": True, "shuffle_aux": False},
    "v8_t2_shuffled": {"num_loops": 2, "reset_before_step": None, "use_aux": True, "shuffle_aux": True},
}


class AuxiliaryIntermediateHead(nn.Module):
    """Training-only linear probe reading slots[0:slot_count] at aux_layer after loop 1."""

    def __init__(self, width: int, num_classes: int, slot_count: int = 4):
        super().__init__()
        self.slot_count = int(slot_count)
        self.norm = nn.LayerNorm(width)
        self.proj = nn.Linear(width, num_classes)

    def forward(self, slots: torch.Tensor) -> torch.Tensor:
        pooled = slots[:, :self.slot_count, :].float().mean(dim=1)
        return self.proj(self.norm(pooled))


def format_target_completion(row, *, mode: str = "short_suffix"):
    """Build assistant completion inside thinking-on template: `<suffix></think>\n<answer><eos>`."""
    if mode == "full_trace":
        body = row["full_trace"]
    elif mode == "direct":
        body = ""
    else:
        body = row["short_suffix"]
    if body:
        return f"{body}\n</think>\n{row['answer']}"
    return f"</think>\n{row['answer']}"


def build_shuffled_labels(rows, seed: int):
    """Shuffle intermediate_id strictly within each (family, depth) stratum."""
    rng = random.Random(f"v8-sft-shuffle:{seed}")
    by_stratum = defaultdict(list)
    for idx, row in enumerate(rows):
        by_stratum[(row["family"], row["depth"])].append(idx)
    shuffled = [row["intermediate_id"] for row in rows]
    for indices in by_stratum.values():
        vals = [rows[i]["intermediate_id"] for i in indices]
        rng.shuffle(vals)
        for i, v in zip(indices, vals):
            shuffled[i] = v
    return shuffled


def make_sft_optimizer(model, aux_head, body_lr: float, gate_lr: float, weight_decay: float):
    gate_params, body_params = [], []
    for name, param in v8_parameters(model).items():
        if name.endswith("readout_gate") or name.endswith("step_beta"):
            gate_params.append(param)
        else:
            body_params.append(param)
    if aux_head is not None:
        body_params.extend(list(aux_head.parameters()))
    return torch.optim.AdamW([
        {"params": body_params, "lr": body_lr, "weight_decay": weight_decay},
        {"params": gate_params, "lr": gate_lr, "weight_decay": 0.0},
    ])


def train_sft_branch(
    model,
    tokenizer,
    train_rows,
    *,
    branch_name: str,
    num_slots: int,
    rank: int,
    aux_layer: int,
    aux_weight: float,
    target_mode: str,
    steps: int,
    batch_size: int,
    body_lr: float,
    gate_lr: float,
    seed: int,
    out_dir: Path,
):
    spec = BRANCH_SPECS[branch_name]
    torch.manual_seed(seed)
    branch_dir = out_dir / branch_name
    branch_dir.mkdir(parents=True, exist_ok=True)

    detach_v8(model)
    attach_v8(
        model,
        layers=V8_DEFAULT_LAYERS,
        num_slots=num_slots,
        num_loops=spec["num_loops"],
        rank=rank,
        reset_before_step=spec["reset_before_step"],
    )

    width = model.config.hidden_size
    aux_head = None
    if spec["use_aux"] and aux_weight > 0.0:
        aux_head = AuxiliaryIntermediateHead(width, len(INTERMEDIATE_VOCAB), slot_count=min(4, num_slots)).cuda()

    optimizer = make_sft_optimizer(model, aux_head, body_lr=body_lr, gate_lr=gate_lr, weight_decay=0.01)
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    # Pre-tokenize training examples for fast deterministic batching.
    aux_labels = build_shuffled_labels(train_rows, seed) if spec["shuffle_aux"] else [r["intermediate_id"] for r in train_rows]
    encoded = []
    for row, aux_y in zip(train_rows, aux_labels):
        p_text = render_problem(tokenizer, row)
        t_text = format_target_completion(row, mode=target_mode)
        p_ids = tokenizer.encode(p_text, add_special_tokens=False)
        t_ids = tokenizer.encode(t_text, add_special_tokens=False) + [eos_id]
        encoded.append((p_ids, t_ids, aux_y))

    rng = random.Random(f"v8-sft-order:{seed}")
    order = list(range(len(encoded)))
    cursor = 0
    logs = []
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        batch_items = []
        for _ in range(batch_size):
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            batch_items.append(encoded[order[cursor]])
            cursor += 1

        max_len = max(len(p) + len(t) for p, t, _ in batch_items)
        input_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long, device="cuda")
        attn_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device="cuda")
        labels = torch.full((batch_size, max_len), -100, dtype=torch.long, device="cuda")
        plens = torch.zeros((batch_size,), dtype=torch.long, device="cuda")
        aux_targets = torch.tensor([y for _, _, y in batch_items], dtype=torch.long, device="cuda")

        for i, (p_ids, t_ids, _) in enumerate(batch_items):
            p_len = len(p_ids)
            total = p_len + len(t_ids)
            input_ids[i, :p_len] = torch.tensor(p_ids, dtype=torch.long)
            input_ids[i, p_len:total] = torch.tensor(t_ids, dtype=torch.long)
            attn_mask[i, :total] = 1
            labels[i, p_len:total] = torch.tensor(t_ids, dtype=torch.long)
            plens[i] = p_len

        optimizer.zero_grad(set_to_none=True)
        capture_keys = [(aux_layer, 0)] if aux_head is not None else None
        with v8_prompt_context(model, plens), v8_slot_hooks(model, capture_keys=capture_keys) as cap_box:
            logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
            shift_logits = logits[:, :-1, :].float()
            shift_labels = labels[:, 1:]
            ce_loss = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.shape[-1]),
                shift_labels.reshape(-1),
                ignore_index=-100,
            )
            aux_loss = torch.tensor(0.0, device="cuda")
            aux_acc = 0.0
            if aux_head is not None and cap_box is not None and cap_box[(aux_layer, 0)] is not None:
                aux_logits = aux_head(cap_box[(aux_layer, 0)])
                aux_loss = F.cross_entropy(aux_logits, aux_targets)
                aux_acc = float((aux_logits.argmax(dim=-1) == aux_targets).float().mean().item())
            loss = ce_loss + aux_weight * aux_loss

        loss.backward()
        all_params = list(v8_parameters(model).values()) + (list(aux_head.parameters()) if aux_head is not None else [])
        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_params, 1.0).item())
        optimizer.step()

        logs.append({
            "step": step,
            "ce_loss": float(ce_loss.detach().item()),
            "aux_loss": float(aux_loss.detach().item()),
            "aux_acc": aux_acc,
            "total_loss": float(loss.detach().item()),
            "grad_norm": grad_norm,
            "elapsed_sec": time.perf_counter() - t0,
        })
        if step % max(1, steps // 8) == 0 or step == steps:
            gstats = v8_gate_stats(model)
            g_mean = float(np.mean([v["readout_gate_abs_mean"] for v in gstats.values()]))
            print(
                f"[{branch_name:15s} {step:4d}/{steps}] ce={logs[-1]['ce_loss']:.4f} "
                f"aux={logs[-1]['aux_loss']:.4f} (acc={aux_acc*100:4.1f}%) "
                f"|gate|={g_mean:.4f} t={logs[-1]['elapsed_sec']:.1f}s",
                flush=True,
            )

    write_rows(branch_dir / "train.jsonl", logs)
    ckpt_dir = branch_dir / "checkpoint"
    save_v8(model, ckpt_dir, {
        "branch": branch_name,
        "spec": spec,
        "seed": seed,
        "steps": steps,
        "batch_size": batch_size,
        "target_mode": target_mode,
        "aux_layer": aux_layer,
        "aux_weight": aux_weight if spec["use_aux"] else 0.0,
        "gate_stats": v8_gate_stats(model),
    })
    return ckpt_dir, {
        "branch": branch_name,
        "steps": steps,
        "train_seconds": time.perf_counter() - t0,
        "final_ce": logs[-1]["ce_loss"],
        "final_aux_loss": logs[-1]["aux_loss"],
        "final_aux_acc": logs[-1]["aux_acc"],
        "peak_vram_mib": float(torch.cuda.max_memory_allocated() / (1024 * 1024)),
        "gate_stats": v8_gate_stats(model),
    }


@torch.inference_mode()
def evaluate_generation(model, tokenizer, eval_rows, *, branch_name: str, cap: int, out_dir: Path):
    model.eval()
    # Warm-up 1 pass before timing.
    if eval_rows:
        clear_v8_cache(model)
        _ = rollout(model, tokenizer, eval_rows[0], min(32, cap), sampling=None, copies=1)

    records = []
    t0 = time.perf_counter()
    for idx, row in enumerate(eval_rows, 1):
        p_text = render_problem(tokenizer, row)
        p_tokens = len(tokenizer.encode(p_text, add_special_tokens=False))
        clear_v8_cache(model)
        res = rollout(model, tokenizer, row, cap, sampling=None, copies=1, prompt=p_text)[0]
        total_comp = int(res["output_tokens"])
        think_tok = int(res["thinking_tokens"])
        ans_tok = max(0, total_comp - think_tok)
        records.append({
            "id": row["id"],
            "family": row["family"],
            "depth": row["depth"],
            "bucket": f"{row['family']}_d{row['depth']}",
            "correct": bool(res["correct"]),
            "answer": res["answer"],
            "expected": row["answer"],
            "prompt_tokens": p_tokens,
            "thinking_tokens": think_tok,
            "answer_tokens": ans_tok,
            "total_completion_tokens": total_comp,
            "format_status": res["format_status"],
            "stop_reason": res["stop_reason"],
            "seconds": float(res["seconds"]),
        })
        if idx % max(1, len(eval_rows) // 4) == 0 or idx == len(eval_rows):
            acc = sum(r["correct"] for r in records) / len(records)
            med_tot = median([r["total_completion_tokens"] for r in records])
            print(f"  [eval {branch_name:15s} {idx:3d}/{len(eval_rows)}] acc={acc*100:5.1f}% med_tot={med_tot:6.1f} t={time.perf_counter()-t0:.1f}s", flush=True)

    write_rows(out_dir / f"eval-{branch_name}.jsonl", records)

    def _agg(items):
        n = len(items)
        if not n:
            return {}
        n_correct = sum(r["correct"] for r in items)
        tot_toks = sum(r["total_completion_tokens"] for r in items)
        secs = sorted(r["seconds"] for r in items)
        return {
            "n": n,
            "accuracy": n_correct / n,
            "correct_count": n_correct,
            "invalid_thinking": sum(r["format_status"] == "invalid_thinking" for r in items),
            "cap_hits": sum(r["stop_reason"] == "token_cap" for r in items),
            "median_thinking_tokens": float(median([r["thinking_tokens"] for r in items])),
            "median_total_completion_tokens": float(median([r["total_completion_tokens"] for r in items])),
            "tokens_per_correct": float(tot_toks / n_correct) if n_correct > 0 else None,
            "mean_seconds": float(np.mean(secs)),
            "p50_seconds": float(np.percentile(secs, 50)),
            "p95_seconds": float(np.percentile(secs, 95)),
        }

    by_bucket = defaultdict(list)
    for r in records:
        by_bucket[r["bucket"]].append(r)
    return records, {"overall": _agg(records), "by_bucket": {k: _agg(by_bucket[k]) for k in sorted(by_bucket)}}


@torch.inference_mode()
def evaluate_counterfactual_swaps(
    model,
    tokenizer,
    cf_pairs,
    *,
    branch_name: str,
    swap_layers,
    cap: int,
    seed: int,
    out_dir: Path,
):
    """Run Section 6 3-answer counterfactual slot-swap evaluation after loop 1 (step_idx=0)."""
    model.eval()
    capture_keys = [(layer_idx, 0) for layer_idx in swap_layers]

    # Pre-capture step-0 slots for each prompt A, B, same_mid.
    rng = random.Random(f"v8-cf-rand:{seed}")
    by_stratum = defaultdict(list)
    for i, p in enumerate(cf_pairs):
        by_stratum[(p["family"], p["depth"])].append(i)

    def _run_with_hooks(prompt_text, expected_ans, family, *, cap_keys=None, swap_map=None):
        dummy_row = {"id": "cf", "family": family, "prompt": prompt_text, "answer": expected_ans}
        rendered = render_problem(tokenizer, dummy_row)
        clear_v8_cache(model)
        with v8_slot_hooks(model, capture_keys=cap_keys, swap=swap_map) as cap_box:
            res = rollout(model, tokenizer, dummy_row, cap, sampling=None, copies=1, prompt=rendered)[0]
        captured = None
        if cap_box is not None:
            captured = {k: v.detach().clone() for k, v in cap_box.items() if k != "__all__" and v is not None}
        return res, captured

    # First pass: run A, B, and same_mid to capture slots and baseline answers.
    base_cache = []
    for pair in cf_pairs:
        res_a, cap_a = _run_with_hooks(pair["prompt_a"], pair["ans_a"], pair["family"], cap_keys=capture_keys)
        res_b, cap_b = _run_with_hooks(pair["prompt_b"], pair["ans_b"], pair["family"], cap_keys=capture_keys)
        _, cap_same = _run_with_hooks(pair["prompt_same_mid"], pair["ans_a"], pair["family"], cap_keys=capture_keys)
        base_cache.append((res_a, cap_a, res_b, cap_b, cap_same))

    # Second pass: run 4 interventions on A (self, donor, same_mid, random).
    records = []
    for idx, (pair, (res_a, cap_a, res_b, cap_b, cap_same)) in enumerate(zip(cf_pairs, base_cache)):
        pool = [j for j in by_stratum[(pair["family"], pair["depth"])] if j != idx]
        rand_idx = rng.choice(pool) if pool else idx
        cap_rand = base_cache[rand_idx][3]  # donor slots from another problem in same stratum

        def _classify(ans):
            if ans == pair["ans_recomb"]:
                return "recomb"
            if ans == pair["ans_a"]:
                return "orig_a"
            if ans == pair["ans_b"]:
                return "donor_b"
            return "other"

        interventions = {}
        for mode_name, smap in (
            ("self_swap", cap_a),
            ("donor_swap", cap_b),
            ("same_mid_swap", cap_same),
            ("random_swap", cap_rand),
        ):
            r_int, _ = _run_with_hooks(pair["prompt_a"], pair["ans_recomb"], pair["family"], swap_map=smap)
            interventions[mode_name] = {
                "answer": r_int["answer"],
                "outcome": _classify(r_int["answer"]),
            }

        records.append({
            "id": pair["id"],
            "family": pair["family"],
            "depth": pair["depth"],
            "a_correct": bool(res_a["correct"]),
            "b_correct": bool(res_b["correct"]),
            "both_base_correct": bool(res_a["correct"] and res_b["correct"]),
            "ans_a": pair["ans_a"],
            "ans_b": pair["ans_b"],
            "ans_recomb": pair["ans_recomb"],
            "interventions": interventions,
        })

    write_rows(out_dir / f"counterfactual-{branch_name}.jsonl", records)

    def _dist(items):
        n = len(items)
        if not n:
            return {"n": 0}
        out = {"n": n}
        for mode in ("self_swap", "donor_swap", "same_mid_swap", "random_swap"):
            counts = defaultdict(int)
            for r in items:
                counts[r["interventions"][mode]["outcome"]] += 1
            out[mode] = {k: counts[k] / n for k in ("recomb", "orig_a", "donor_b", "other")}
        # Paired bootstrap for donor_swap recomb - random_swap recomb.
        rng_b = np.random.default_rng(seed)
        diffs = np.array([
            int(r["interventions"]["donor_swap"]["outcome"] == "recomb")
            - int(r["interventions"]["random_swap"]["outcome"] == "recomb")
            for r in items
        ], dtype=np.float64)
        boots = diffs[rng_b.integers(n, size=(5000, n))].mean(axis=1)
        out["donor_minus_random_recomb"] = {
            "diff": float(diffs.mean()),
            "ci95": np.quantile(boots, [0.025, 0.975]).tolist(),
        }
        return out

    qualified = [r for r in records if r["both_base_correct"]]
    return {"all": _dist(records), "qualified_both_correct": _dist(qualified)}


def paired_acc_tok(left_rows, right_rows, *, seed: int = 42, draws: int = 5000):
    left = {r["id"]: r for r in left_rows}
    right = {r["id"]: r for r in right_rows}
    ids = sorted(left.keys())
    rng = np.random.default_rng(seed)
    acc_d = np.array([int(left[i]["correct"]) - int(right[i]["correct"]) for i in ids], dtype=np.float64)
    tok_d = np.array([left[i]["total_completion_tokens"] - right[i]["total_completion_tokens"] for i in ids], dtype=np.float64)
    sec_d = np.array([left[i]["seconds"] - right[i]["seconds"] for i in ids], dtype=np.float64)
    idx = rng.integers(len(ids), size=(draws, len(ids)))
    return {
        "n": len(ids),
        "acc_diff": float(acc_d.mean()),
        "acc_ci95": np.quantile(acc_d[idx].mean(axis=1), [0.025, 0.975]).tolist(),
        "tok_diff": float(tok_d.mean()),
        "tok_ci95": np.quantile(tok_d[idx].mean(axis=1), [0.025, 0.975]).tolist(),
        "sec_diff": float(sec_d.mean()),
        "sec_ci95": np.quantile(sec_d[idx].mean(axis=1), [0.025, 0.975]).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description="v8 SFT + Intermediate Supervision + 3-Answer Counterfactual")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=202612)
    parser.add_argument("--branches", nargs="+", default=["v8_t0", "v8_t1", "v8_t2", "v8_t2_reset", "v8_t2_shuffled"])
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-slots", type=int, default=8)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--aux-layer", type=int, default=14)
    parser.add_argument("--aux-weight", type=float, default=0.5)
    parser.add_argument("--target-mode", choices=("short_suffix", "full_trace", "direct"), default="short_suffix")
    parser.add_argument("--cap", type=int, default=256)
    parser.add_argument("--test-size", type=int, default=128)
    parser.add_argument("--cf-count", type=int, default=40)
    parser.add_argument("--body-lr", type=float, default=5e-4)
    parser.add_argument("--gate-lr", type=float, default=5e-3)
    args = parser.parse_args()

    if args.smoke:
        args.steps = 4
        args.batch_size = 2
        args.cap = 128
        args.cf_count = 4
        train_n, dev_n, test_n = 16, 8, 8
    else:
        train_n, dev_n, test_n = 2048, 256, args.test_size

    args.output.mkdir(parents=True, exist_ok=True)
    data_dir = args.output / "data"
    manifest = build_v8_dataset(
        data_dir,
        split_seed=args.split_seed,
        train_size=train_n,
        calibration_size=max(8, dev_n // 2),
        dev_size=dev_n,
        test_size=test_n,
    )
    train_rows = read_rows(data_dir / "train.jsonl")
    test_rows = read_rows(data_dir / "test.jsonl")
    cf_pairs = read_rows(data_dir / "counterfactual-test.jsonl")[:args.cf_count]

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

    eval_records = {}
    eval_summaries = {}
    train_summaries = {}
    cf_summaries = {}

    print("=== Evaluating baseline b0 ===", flush=True)
    eval_records["b0"], eval_summaries["b0"] = evaluate_generation(
        model, tokenizer, test_rows, branch_name="b0", cap=args.cap, out_dir=args.output,
    )

    for bname in args.branches:
        print(f"\n=== Training {bname} ===", flush=True)
        torch.cuda.reset_peak_memory_stats()
        _, train_summaries[bname] = train_sft_branch(
            model,
            tokenizer,
            train_rows,
            branch_name=bname,
            num_slots=args.num_slots,
            rank=args.rank,
            aux_layer=args.aux_layer,
            aux_weight=args.aux_weight,
            target_mode=args.target_mode,
            steps=args.steps,
            batch_size=args.batch_size,
            body_lr=args.body_lr,
            gate_lr=args.gate_lr,
            seed=args.seed,
            out_dir=args.output,
        )
        eval_records[bname], eval_summaries[bname] = evaluate_generation(
            model, tokenizer, test_rows, branch_name=bname, cap=args.cap, out_dir=args.output,
        )
        if BRANCH_SPECS[bname]["num_loops"] >= 1:
            print(f"  [counterfactual {bname}] running {len(cf_pairs)} 3-answer swap pairs...", flush=True)
            cf_summaries[bname] = evaluate_counterfactual_swaps(
                model,
                tokenizer,
                cf_pairs,
                branch_name=bname,
                swap_layers=V8_DEFAULT_LAYERS,
                cap=args.cap,
                seed=args.seed,
                out_dir=args.output,
            )
        gc.collect()
        torch.cuda.empty_cache()

    paired = {}
    if "v8_t2" in eval_records:
        for other in ("b0", "v8_t0", "v8_t1", "v8_t2_reset", "v8_t2_shuffled"):
            if other in eval_records:
                paired[f"v8_t2_vs_{other}"] = paired_acc_tok(eval_records["v8_t2"], eval_records[other], seed=args.seed)

    report = {
        "config": {**vars(args), "output": str(args.output)},
        "manifest": manifest,
        "train": train_summaries,
        "eval": eval_summaries,
        "paired": paired,
        "counterfactual": cf_summaries,
    }
    write_json(args.output / "report.json", report)

    print("\n=== v8 SFT + Counterfactual Summary ===")
    for name in ["b0"] + list(args.branches):
        ov = eval_summaries[name]["overall"]
        print(
            f"  {name:15s} acc={ov['accuracy']*100:5.1f}%  med_tot={ov['median_total_completion_tokens']:6.1f}  "
            f"p50={ov['p50_seconds']:.2f}s  cap={ov['cap_hits']}  inv={ov['invalid_thinking']}"
        )


if __name__ == "__main__":
    main()
