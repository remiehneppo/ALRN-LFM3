"""v8 Step 2: RLVR-First GRPO Kill-Test for Parallel K-Slot Recurrent KV-Memory Scratchpad.

Trains and compares on the exact same prompt order and golden-zone difficulty tasks:
  1. b0 (frozen LFM3-1.7B baseline)
  2. v8-static (K=8, T=0: static prefix memory control)
  3. v8-recurrent (K=8, T=2: parallel recurrent KV-memory scratchpad)
  4. v8-recurrent-t0 (knockout: trained v8-recurrent evaluated at T=0)

Key engineering properties:
- Zero extra VRAM for reference model: uses `bypass_v8(model)` on the single frozen LFM3-1.7B.
- Micro-batched per-rollout backward over G=4 rollouts -> low peak VRAM (<8 GiB at cap=1024).
- Exact prefill+decode == full-sequence forward via `v8_prompt_context(model, prompt_len)`.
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
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..common import read_rows, write_json, write_rows
from .data import synthetic
from .scoring import render_problem, rollout, verify_completion
from .v8_scratchpad import (
    V8_DEFAULT_LAYERS,
    attach_v8,
    bypass_v8,
    clear_v8_cache,
    detach_v8,
    load_v8,
    save_v8,
    set_v8_loops,
    v8_gate_stats,
    v8_parameters,
    v8_prompt_context,
)

MODEL_ID = "LiquidAI/LFM3-1.7B"
REVISION = "1da06bec6a819da10b54c67e5c90972b46d81871"
GOLDEN_BBH_TASKS = (
    "logical_deduction_three_objects",
    "word_sorting",
    "boolean_expressions",
    "object_counting",
)
SAMPLING = {"temperature": 0.8, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.0}


def build_splits(data_dir: Path, seed: int, train_groups: int, smoke: bool):
    """Construct disjoint golden-zone train and holdout eval splits."""
    bbh_all = read_rows(data_dir / "bbh.jsonl")
    ood_all = read_rows(data_dir / "ood.jsonl")

    bbh_by_task = defaultdict(list)
    for row in bbh_all:
        if row.get("task") in GOLDEN_BBH_TASKS:
            bbh_by_task[row["task"]].append(row)

    # Split each golden BBH task deterministically: first 8 -> train, next 10 -> holdout eval.
    bbh_train, bbh_eval = [], []
    for task in GOLDEN_BBH_TASKS:
        items = list(bbh_by_task[task])
        random.Random(f"v8-bbh:{seed}:{task}").shuffle(items)
        n_tr = 1 if smoke else min(8, len(items) // 2)
        n_ev = 1 if smoke else min(10, len(items) - n_tr)
        bbh_train.extend(items[:n_tr])
        bbh_eval.extend(items[n_tr:n_tr + n_ev])

    # Generate synthetic depth 4-5 multi-hop pointer & state problems for training (train templates).
    synth_cfg = {"data_seed": 8801, "state_modulus": 11, "multi_template_train": True}
    n_synth_needed = max(4, train_groups - len(bbh_train))
    synth_train = []
    idx = 0
    while len(synth_train) < n_synth_needed:
        row = synthetic(synth_cfg, "train", seed, idx)
        idx += 1
        # Keep depth 4 (harder end of train depths) to match golden zone.
        if row["depth"] < 4:
            continue
        synth_train.append({
            **row,
            "prompt": row["multi_prompt"],
            "eval_bucket": f"train_{row['family']}_d{row['depth']}",
        })

    train_rows = []
    for r in bbh_train:
        train_rows.append({**r, "eval_bucket": f"bbh:{r['task']}"})
    train_rows.extend(synth_train)
    random.Random(f"v8-train-order:{seed}").shuffle(train_rows)
    train_rows = train_rows[:train_groups]

    # Build held-out eval split: OOD pointer d5/d6 + OOD state d5/d6 + held-out golden BBH.
    ood_buckets = defaultdict(list)
    for row in ood_all:
        ood_buckets[f"ood:{row['family']}_d{row['depth']}"].append(row)

    eval_rows = []
    per_ood = 1 if smoke else 15
    for key in sorted(ood_buckets):
        for row in ood_buckets[key][:per_ood]:
            eval_rows.append({**row, "prompt": row["multi_prompt"], "eval_bucket": key})
    for r in bbh_eval:
        eval_rows.append({**r, "eval_bucket": f"bbh:{r['task']}"})

    return train_rows, eval_rows


def compute_reward(result, *, penalty_weight: float, cap: int):
    if result["format_status"] == "invalid_thinking":
        return -0.5
    if not result["correct"]:
        return 0.0
    if penalty_weight <= 0.0:
        return 1.0
    frac = min(result["thinking_tokens"], cap) / float(cap)
    return max(0.2, 1.0 - penalty_weight * frac)


def sequence_logprobs(model, full_ids, prompt_len, *, use_v8: bool):
    """Return per-token log-probabilities for completion tokens [prompt_len .. L-1]."""
    if use_v8:
        with v8_prompt_context(model, prompt_len):
            logits = model(input_ids=full_ids, use_cache=False).logits
    else:
        with torch.no_grad(), bypass_v8(model):
            logits = model(input_ids=full_ids, use_cache=False).logits
    shift_logits = logits[:, prompt_len - 1:-1, :].float()
    shift_labels = full_ids[:, prompt_len:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_lp = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
    return token_lp  # (1, C)


def make_optimizer(model, body_lr: float, gate_lr: float, weight_decay: float):
    gate_params, body_params = [], []
    for name, param in v8_parameters(model).items():
        if name.endswith("readout_gate") or name.endswith("step_beta"):
            gate_params.append(param)
        else:
            body_params.append(param)
    return torch.optim.AdamW([
        {"params": body_params, "lr": body_lr, "weight_decay": weight_decay},
        {"params": gate_params, "lr": gate_lr, "weight_decay": 0.0},
    ])


def train_branch(
    model,
    tokenizer,
    train_rows,
    *,
    branch_name: str,
    num_slots: int,
    num_loops: int,
    rank: int,
    group_size: int,
    cap: int,
    penalty_start: int,
    length_penalty: float,
    kl_beta: float,
    body_lr: float,
    gate_lr: float,
    seed: int,
    out_dir: Path,
):
    torch.manual_seed(seed)
    branch_dir = out_dir / branch_name
    branch_dir.mkdir(parents=True, exist_ok=True)

    detach_v8(model)
    attach_v8(model, layers=V8_DEFAULT_LAYERS, num_slots=num_slots, num_loops=num_loops, rank=rank)
    optimizer = make_optimizer(model, body_lr=body_lr, gate_lr=gate_lr, weight_decay=0.01)

    logs = []
    t_start = time.perf_counter()
    updates = 0
    mixed_groups = 0

    for step, row in enumerate(train_rows, 1):
        prompt_text = render_problem(tokenizer, row)
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
        prompt_len = int(prompt_ids.shape[1])

        # 1. On-policy rollout generation (eval mode, T=0 decode fast path).
        model.eval()
        clear_v8_cache(model)
        results = rollout(model, tokenizer, row, cap, sampling=SAMPLING, copies=group_size, prompt=prompt_text)

        active_penalty = length_penalty if step > penalty_start else 0.0
        rewards = [compute_reward(r, penalty_weight=active_penalty, cap=cap) for r in results]
        r_arr = np.asarray(rewards, dtype=np.float64)
        r_mean, r_std = float(r_arr.mean()), float(r_arr.std())
        correct_cnt = sum(int(r["correct"]) for r in results)
        if 0 < correct_cnt < group_size:
            mixed_groups += 1

        step_log = {
            "step": step,
            "id": row["id"],
            "bucket": row.get("eval_bucket", row["family"]),
            "correct": correct_cnt,
            "group_size": group_size,
            "rewards": rewards,
            "mean_reward": r_mean,
            "std_reward": r_std,
            "thinking_tokens": [r["thinking_tokens"] for r in results],
            "invalid_thinking": sum(int(r["format_status"] == "invalid_thinking") for r in results),
            "cap_hits": sum(int(r["stop_reason"] == "token_cap") for r in results),
            "updated": False,
            "loss": 0.0,
            "kl": 0.0,
            "grad_norm": 0.0,
            "elapsed_sec": time.perf_counter() - t_start,
        }

        if r_std >= 1e-6:
            advantages = [(r - r_mean) / (r_std + 1e-6) for r in rewards]
            optimizer.zero_grad(set_to_none=True)
            total_loss_val = 0.0
            total_kl_val = 0.0
            valid_rollouts = 0

            for res, adv in zip(results, advantages):
                comp_ids = res["completion_ids"]
                if not comp_ids:
                    continue
                comp_t = torch.tensor([comp_ids], dtype=torch.long, device=model.device)
                full_ids = torch.cat([prompt_ids, comp_t], dim=1)

                ref_lp = sequence_logprobs(model, full_ids, prompt_len, use_v8=False)
                pol_lp = sequence_logprobs(model, full_ids, prompt_len, use_v8=True)

                # Unbiased Schulman KL estimator: exp(ref - pol) - (ref - pol) - 1
                diff = (ref_lp - pol_lp).clamp(-20.0, 20.0)
                kl = (torch.exp(diff) - diff - 1.0).mean()
                pg_loss = -(adv * pol_lp.mean())
                loss = (pg_loss + kl_beta * kl) / float(group_size)
                loss.backward()

                total_loss_val += float(loss.detach().item())
                total_kl_val += float(kl.detach().item()) / float(group_size)
                valid_rollouts += 1

            if valid_rollouts > 0:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(v8_parameters(model).values(), 1.0).item())
                optimizer.step()
                updates += 1
                step_log["updated"] = True
                step_log["loss"] = total_loss_val
                step_log["kl"] = total_kl_val
                step_log["grad_norm"] = grad_norm

        logs.append(step_log)
        if step % 8 == 0 or step == len(train_rows):
            recent = logs[-8:]
            acc_recent = sum(x["correct"] for x in recent) / (len(recent) * group_size)
            med_tok = median([t for x in recent for t in x["thinking_tokens"]])
            gstats = v8_gate_stats(model)
            g_mean = np.mean([v["readout_gate_abs_mean"] for v in gstats.values()]) if gstats else 0.0
            print(
                f"[{branch_name} {step:3d}/{len(train_rows)}] "
                f"upd={updates:3d} mixed={mixed_groups:3d} "
                f"acc8={acc_recent*100:5.1f}% med_tok={med_tok:6.1f} "
                f"|gate|={g_mean:.4f} kl={step_log['kl']:.4f} "
                f"t={step_log['elapsed_sec']:.1f}s",
                flush=True,
            )

    write_rows(branch_dir / "train.jsonl", logs)
    ckpt_dir = branch_dir / "checkpoint"
    save_v8(model, ckpt_dir, {
        "branch": branch_name,
        "seed": seed,
        "train_groups": len(train_rows),
        "updates": updates,
        "mixed_groups": mixed_groups,
        "gate_stats": v8_gate_stats(model),
    })
    return ckpt_dir, {
        "branch": branch_name,
        "train_groups": len(train_rows),
        "updates": updates,
        "mixed_groups": mixed_groups,
        "train_seconds": time.perf_counter() - t_start,
        "peak_vram_mib": float(torch.cuda.max_memory_allocated() / (1024 * 1024)),
        "gate_stats": v8_gate_stats(model),
    }


@torch.inference_mode()
def evaluate_branch(model, tokenizer, eval_rows, *, branch_name: str, cap: int, out_dir: Path):
    model.eval()
    rows_out = []
    t0 = time.perf_counter()
    for idx, row in enumerate(eval_rows, 1):
        clear_v8_cache(model)
        res = rollout(model, tokenizer, row, cap, sampling=None, copies=1)[0]
        rows_out.append({
            "id": row["id"],
            "family": row["family"],
            "bucket": row["eval_bucket"],
            "correct": bool(res["correct"]),
            "thinking_tokens": int(res["thinking_tokens"]),
            "output_tokens": int(res["output_tokens"]),
            "format_status": res["format_status"],
            "stop_reason": res["stop_reason"],
            "seconds": float(res["seconds"]),
        })
        if idx % 20 == 0 or idx == len(eval_rows):
            acc = sum(r["correct"] for r in rows_out) / len(rows_out)
            med = median([r["thinking_tokens"] for r in rows_out])
            print(f"  [eval {branch_name} {idx:3d}/{len(eval_rows)}] acc={acc*100:5.1f}% med_tok={med:6.1f} t={time.perf_counter()-t0:.1f}s", flush=True)

    write_rows(out_dir / f"eval-{branch_name}.jsonl", rows_out)
    return rows_out


def summarize_eval(rows_out):
    by_bucket = defaultdict(list)
    for r in rows_out:
        by_bucket[r["bucket"]].append(r)

    def _agg(items):
        n = len(items)
        if not n:
            return {}
        return {
            "n": n,
            "accuracy": sum(r["correct"] for r in items) / n,
            "invalid_thinking": sum(r["format_status"] == "invalid_thinking" for r in items),
            "cap_hits": sum(r["stop_reason"] == "token_cap" for r in items),
            "median_thinking_tokens": float(median([r["thinking_tokens"] for r in items])),
            "mean_seconds": sum(r["seconds"] for r in items) / n,
        }

    return {"overall": _agg(rows_out), "by_bucket": {k: _agg(by_bucket[k]) for k in sorted(by_bucket)}}


def paired_compare(left_rows, right_rows, *, draws=5000, seed=42):
    left = {r["id"]: r for r in left_rows}
    right = {r["id"]: r for r in right_rows}
    ids = sorted(left.keys())
    rng = np.random.default_rng(seed)

    acc_diffs = np.array([int(left[i]["correct"]) - int(right[i]["correct"]) for i in ids], dtype=np.float64)
    sec_diffs = np.array([left[i]["seconds"] - right[i]["seconds"] for i in ids], dtype=np.float64)
    tok_diffs = np.array([left[i]["thinking_tokens"] - right[i]["thinking_tokens"] for i in ids], dtype=np.float64)

    idx = rng.integers(len(ids), size=(draws, len(ids)))
    acc_boot = acc_diffs[idx].mean(axis=1)
    sec_boot = sec_diffs[idx].mean(axis=1)
    tok_boot = tok_diffs[idx].mean(axis=1)

    both = [i for i in ids if left[i]["correct"] and right[i]["correct"]]
    both_tok_left = float(median([left[i]["thinking_tokens"] for i in both])) if both else None
    both_tok_right = float(median([right[i]["thinking_tokens"] for i in both])) if both else None
    both_sec_diff = float(np.mean([left[i]["seconds"] - right[i]["seconds"] for i in both])) if both else None

    return {
        "n": len(ids),
        "wins": int((acc_diffs > 0).sum()),
        "losses": int((acc_diffs < 0).sum()),
        "acc_diff": float(acc_diffs.mean()),
        "acc_ci95": np.quantile(acc_boot, [0.025, 0.975]).tolist(),
        "mean_sec_diff": float(sec_diffs.mean()),
        "sec_ci95": np.quantile(sec_boot, [0.025, 0.975]).tolist(),
        "mean_tok_diff": float(tok_diffs.mean()),
        "tok_ci95": np.quantile(tok_boot, [0.025, 0.975]).tolist(),
        "both_correct_n": len(both),
        "both_correct_med_tok_left": both_tok_left,
        "both_correct_med_tok_right": both_tok_right,
        "both_correct_mean_sec_diff": both_sec_diff,
    }


def main():
    parser = argparse.ArgumentParser(description="v8 RLVR-First GRPO Kill-Test")
    parser.add_argument("--data-dir", type=Path, default=Path("runs/latent-pilot-v6/data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-groups", type=int, default=128)
    parser.add_argument("--penalty-start", type=int, default=64)
    parser.add_argument("--length-penalty", type=float, default=0.35)
    parser.add_argument("--kl-beta", type=float, default=0.02)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--cap", type=int, default=1024)
    parser.add_argument("--num-slots", type=int, default=8)
    parser.add_argument("--num-loops", type=int, default=2)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--body-lr", type=float, default=5e-4)
    parser.add_argument("--gate-lr", type=float, default=5e-3)
    args = parser.parse_args()

    if args.smoke:
        args.train_groups = 4
        args.penalty_start = 2
        args.cap = 256

    args.output.mkdir(parents=True, exist_ok=True)
    train_rows, eval_rows = build_splits(args.data_dir, args.seed, args.train_groups, args.smoke)
    write_rows(args.output / "train-split.jsonl", train_rows)
    write_rows(args.output / "eval-split.jsonl", eval_rows)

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

    torch.cuda.reset_peak_memory_stats()

    # 1. Baseline b0 eval
    print("=== Evaluating baseline b0 ===", flush=True)
    eval_b0 = evaluate_branch(model, tokenizer, eval_rows, branch_name="b0", cap=args.cap, out_dir=args.output)

    # 2. Train & eval v8-static (T=0)
    print("\n=== Training v8-static (K=%d, T=0) ===" % args.num_slots, flush=True)
    static_ckpt, static_train = train_branch(
        model, tokenizer, train_rows,
        branch_name="v8-static", num_slots=args.num_slots, num_loops=0, rank=args.rank,
        group_size=args.group_size, cap=args.cap, penalty_start=args.penalty_start,
        length_penalty=args.length_penalty, kl_beta=args.kl_beta,
        body_lr=args.body_lr, gate_lr=args.gate_lr, seed=args.seed, out_dir=args.output,
    )
    eval_static = evaluate_branch(model, tokenizer, eval_rows, branch_name="v8-static", cap=args.cap, out_dir=args.output)
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Train & eval v8-recurrent (T=num_loops)
    print("\n=== Training v8-recurrent (K=%d, T=%d) ===" % (args.num_slots, args.num_loops), flush=True)
    rec_ckpt, rec_train = train_branch(
        model, tokenizer, train_rows,
        branch_name="v8-recurrent", num_slots=args.num_slots, num_loops=args.num_loops, rank=args.rank,
        group_size=args.group_size, cap=args.cap, penalty_start=args.penalty_start,
        length_penalty=args.length_penalty, kl_beta=args.kl_beta,
        body_lr=args.body_lr, gate_lr=args.gate_lr, seed=args.seed, out_dir=args.output,
    )
    eval_rec = evaluate_branch(model, tokenizer, eval_rows, branch_name="v8-recurrent", cap=args.cap, out_dir=args.output)

    # 4. Knockout eval: v8-recurrent evaluated at T=0
    print("\n=== Evaluating knockout v8-recurrent-t0 ===", flush=True)
    set_v8_loops(model, 0)
    eval_rec_t0 = evaluate_branch(model, tokenizer, eval_rows, branch_name="v8-recurrent-t0", cap=args.cap, out_dir=args.output)

    report = {
        "config": {
            "model": MODEL_ID,
            "revision": REVISION,
            "layers": V8_DEFAULT_LAYERS,
            "smoke": args.smoke,
            "seed": args.seed,
            "train_groups": len(train_rows),
            "eval_cases": len(eval_rows),
            "penalty_start": args.penalty_start,
            "length_penalty": args.length_penalty,
            "kl_beta": args.kl_beta,
            "group_size": args.group_size,
            "cap": args.cap,
            "num_slots": args.num_slots,
            "num_loops": args.num_loops,
            "rank": args.rank,
            "body_lr": args.body_lr,
            "gate_lr": args.gate_lr,
        },
        "train": {
            "v8-static": static_train,
            "v8-recurrent": rec_train,
        },
        "eval": {
            "b0": summarize_eval(eval_b0),
            "v8-static": summarize_eval(eval_static),
            "v8-recurrent": summarize_eval(eval_rec),
            "v8-recurrent-t0": summarize_eval(eval_rec_t0),
        },
        "paired": {
            "recurrent_vs_b0": paired_compare(eval_rec, eval_b0, seed=args.seed),
            "static_vs_b0": paired_compare(eval_static, eval_b0, seed=args.seed),
            "recurrent_vs_static": paired_compare(eval_rec, eval_static, seed=args.seed),
            "recurrent_vs_knockout_t0": paired_compare(eval_rec, eval_rec_t0, seed=args.seed),
        },
    }
    write_json(args.output / "report.json", report)
    print("\n=== v8 GRPO Kill-Test Complete ===")
    for name in ("b0", "v8-static", "v8-recurrent", "v8-recurrent-t0"):
        ov = report["eval"][name]["overall"]
        print(
            f"  {name:18s} acc={ov['accuracy']*100:5.1f}%  "
            f"med_tok={ov['median_thinking_tokens']:6.1f}  "
            f"sec={ov['mean_seconds']:.2f}s  "
            f"inv={ov['invalid_thinking']}  cap={ov['cap_hits']}"
        )


if __name__ == "__main__":
    main()
