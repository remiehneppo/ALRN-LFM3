"""v8 Step 2: Zero-Shot Transfer Evaluation of GRPO v8 checkpoints on unseen math benchmarks.

Evaluates `b0`, `v8-static` (T=0), and `v8-recurrent` (T=2) checkpoints from a completed
`v8_grpo` run on strictly unseen `gsm_test` and `svamp` problems (never seen during GRPO),
measuring accuracy, thinking tokens, total completion tokens, tokens/correct, wall-clock
latency (p50/p95/mean), and paired bootstrap 95% CIs.
"""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..common import read_rows, write_json, write_rows
from .scoring import render_problem, rollout
from .v8_scratchpad import (
    V8_DEFAULT_LAYERS,
    attach_v8,
    bypass_v8,
    clear_v8_cache,
    detach_v8,
    load_v8,
)

MODEL_ID = "LiquidAI/LFM3-1.7B"
REVISION = "1da06bec6a819da10b54c67e5c90972b46d81871"


@torch.inference_mode()
def eval_split(model, tokenizer, rows, *, branch_name: str, cap: int, out_dir: Path):
    model.eval()
    if rows:
        clear_v8_cache(model)
        _ = rollout(model, tokenizer, rows[0], min(32, cap), sampling=None, copies=1)

    records = []
    t0 = time.perf_counter()
    for idx, row in enumerate(rows, 1):
        p_text = render_problem(tokenizer, row)
        clear_v8_cache(model)
        res = rollout(model, tokenizer, row, cap, sampling=None, copies=1, prompt=p_text)[0]
        records.append({
            "id": row["id"],
            "family": row["family"],
            "correct": bool(res["correct"]),
            "answer": res["answer"],
            "expected": row["answer"],
            "thinking_tokens": int(res["thinking_tokens"]),
            "total_completion_tokens": int(res["output_tokens"]),
            "format_status": res["format_status"],
            "stop_reason": res["stop_reason"],
            "seconds": float(res["seconds"]),
        })
        if idx % 25 == 0 or idx == len(rows):
            acc = sum(r["correct"] for r in records) / len(records)
            med = median([r["thinking_tokens"] for r in records])
            print(f"  [transfer {branch_name:14s} {idx:3d}/{len(rows)}] acc={acc*100:5.1f}% med_think={med:6.1f} t={time.perf_counter()-t0:.1f}s", flush=True)

    write_rows(out_dir / f"transfer-{branch_name}.jsonl", records)

    def _agg(items):
        n = len(items)
        if not n:
            return {}
        nc = sum(r["correct"] for r in items)
        tot = sum(r["total_completion_tokens"] for r in items)
        secs = sorted(r["seconds"] for r in items)
        return {
            "n": n,
            "accuracy": nc / n,
            "correct": nc,
            "invalid_thinking": sum(r["format_status"] == "invalid_thinking" for r in items),
            "cap_hits": sum(r["stop_reason"] == "token_cap" for r in items),
            "median_thinking_tokens": float(median([r["thinking_tokens"] for r in items])),
            "median_total_completion_tokens": float(median([r["total_completion_tokens"] for r in items])),
            "tokens_per_correct": float(tot / nc) if nc else None,
            "mean_seconds": float(np.mean(secs)),
            "p50_seconds": float(np.percentile(secs, 50)),
            "p95_seconds": float(np.percentile(secs, 95)),
        }

    by_fam = defaultdict(list)
    for r in records:
        by_fam[r["family"]].append(r)
    return records, {"overall": _agg(records), "by_family": {k: _agg(by_fam[k]) for k in sorted(by_fam)}}


def paired_stats(left_rows, right_rows, *, seed=42, draws=5000):
    left = {r["id"]: r for r in left_rows}
    right = {r["id"]: r for r in right_rows}
    ids = sorted(left.keys())
    rng = np.random.default_rng(seed)
    acc_d = np.array([int(left[i]["correct"]) - int(right[i]["correct"]) for i in ids], dtype=np.float64)
    tok_d = np.array([left[i]["total_completion_tokens"] - right[i]["total_completion_tokens"] for i in ids], dtype=np.float64)
    sec_d = np.array([left[i]["seconds"] - right[i]["seconds"] for i in ids], dtype=np.float64)
    idx = rng.integers(len(ids), size=(draws, len(ids)))
    both = [i for i in ids if left[i]["correct"] and right[i]["correct"]]
    return {
        "n": len(ids),
        "wins": int((acc_d > 0).sum()),
        "losses": int((acc_d < 0).sum()),
        "acc_diff": float(acc_d.mean()),
        "acc_ci95": np.quantile(acc_d[idx].mean(axis=1), [0.025, 0.975]).tolist(),
        "tok_diff": float(tok_d.mean()),
        "tok_ci95": np.quantile(tok_d[idx].mean(axis=1), [0.025, 0.975]).tolist(),
        "sec_diff": float(sec_d.mean()),
        "sec_ci95": np.quantile(sec_d[idx].mean(axis=1), [0.025, 0.975]).tolist(),
        "both_correct_n": len(both),
        "both_correct_med_think_left": float(median([left[i]["thinking_tokens"] for i in both])) if both else None,
        "both_correct_med_think_right": float(median([right[i]["thinking_tokens"] for i in both])) if both else None,
        "both_correct_mean_sec_diff": float(np.mean([left[i]["seconds"] - right[i]["seconds"] for i in both])) if both else None,
    }


def main():
    parser = argparse.ArgumentParser(description="v8 Zero-Shot Transfer Evaluation on GSM8K & SVAMP")
    parser.add_argument("--source", type=Path, default=Path("runs/v8-grpo-killtest-seed42"))
    parser.add_argument("--data-dir", type=Path, default=Path("runs/latent-pilot-v6/data"))
    parser.add_argument("--output", type=Path, default=Path("runs/v8-transfer-seed42"))
    parser.add_argument("--per-family", type=int, default=100)
    parser.add_argument("--cap", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    gsm_rows = read_rows(args.data_dir / "gsm_test.jsonl")[:args.per_family]
    svamp_rows = read_rows(args.data_dir / "svamp.jsonl")[:args.per_family]
    rows = gsm_rows + svamp_rows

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

    recs, sums = {}, {}

    print("=== Transfer eval: b0 ===", flush=True)
    recs["b0"], sums["b0"] = eval_split(model, tokenizer, rows, branch_name="b0", cap=args.cap, out_dir=args.output)

    for bname, loops in (("v8-static", 0), ("v8-recurrent", 2)):
        ckpt = args.source / bname / "checkpoint"
        print(f"\n=== Transfer eval: {bname} ({ckpt}) ===", flush=True)
        detach_v8(model)
        attach_v8(model, layers=V8_DEFAULT_LAYERS, num_slots=8, num_loops=loops, rank=32)
        load_v8(model, ckpt)
        recs[bname], sums[bname] = eval_split(model, tokenizer, rows, branch_name=bname, cap=args.cap, out_dir=args.output)

    report = {
        "source": str(args.source),
        "per_family": args.per_family,
        "cap": args.cap,
        "eval": sums,
        "paired": {
            "static_vs_b0": paired_stats(recs["v8-static"], recs["b0"], seed=args.seed),
            "recurrent_vs_b0": paired_stats(recs["v8-recurrent"], recs["b0"], seed=args.seed),
            "recurrent_vs_static": paired_stats(recs["v8-recurrent"], recs["v8-static"], seed=args.seed),
        },
    }
    write_json(args.output / "report.json", report)
    print("\n=== v8 Zero-Shot Transfer Summary (GSM8K + SVAMP) ===")
    for name in ("b0", "v8-static", "v8-recurrent"):
        ov = sums[name]["overall"]
        print(
            f"  {name:14s} acc={ov['accuracy']*100:5.1f}%  med_think={ov['median_thinking_tokens']:6.1f}  "
            f"p50={ov['p50_seconds']:.2f}s  inv={ov['invalid_thinking']}  cap={ov['cap_hits']}"
        )


if __name__ == "__main__":
    main()
