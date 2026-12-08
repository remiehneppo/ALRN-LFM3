"""Phase v8b-0: Zero-Train Pareto Sweep over inference-time `gate_scale` (alpha).

Evaluates an existing `v8-static` checkpoint (default: seed 123) across
alpha in {0.50, 0.70, 0.85, 1.00} (plus b0 at alpha=0.0) on `grpo_validation.jsonl`
(128 dev GSM8K problems) at both cap=1024 and cap=2048.

Because greedy decoding is prefix-deterministic, each problem is rolled out once at
cap=2048 and exact cap=1024 metrics are derived via `derive_at_cap`.
"""

import argparse
from pathlib import Path
from statistics import median
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..common import read_rows, write_json, write_rows
from .scoring import render_problem, rollout
from .v8_grpo import MODEL_ID, REVISION
from .v8_longcap_eval import derive_at_cap
from .v8_scratchpad import (
    V8_DEFAULT_LAYERS,
    attach_v8,
    bypass_v8,
    clear_v8_cache,
    detach_v8,
    load_v8,
    set_v8_gate_scale,
)


def summarize_records(records):
    n = len(records)
    if not n:
        return {}
    nc = sum(r["correct"] for r in records)
    tot = sum(r["total_completion_tokens"] for r in records)
    secs = sorted(r["seconds"] for r in records)
    return {
        "n": n,
        "accuracy": nc / n,
        "correct": nc,
        "invalid_thinking": sum(r["format_status"] == "invalid_thinking" for r in records),
        "cap_hits": sum(r["stop_reason"] == "token_cap" for r in records),
        "median_thinking_tokens": float(median([r["thinking_tokens"] for r in records])),
        "median_total_completion_tokens": float(median([r["total_completion_tokens"] for r in records])),
        "tokens_per_correct": float(tot / nc) if nc else None,
        "mean_seconds": float(np.mean(secs)),
        "p50_seconds": float(np.percentile(secs, 50)),
        "p95_seconds": float(np.percentile(secs, 95)),
    }


@torch.inference_mode()
def eval_dual_cap(model, tokenizer, rows, *, label: str, max_cap: int = 2048, short_cap: int = 1024):
    """Run greedy decoding once at `max_cap` and derive exact results at `short_cap` and `max_cap`."""
    model.eval()
    if rows:
        clear_v8_cache(model)
        _ = rollout(model, tokenizer, rows[0], min(32, max_cap), sampling=None, copies=1)

    recs_short, recs_long = [], []
    t0 = time.perf_counter()
    for idx, row in enumerate(rows, 1):
        p_text = render_problem(tokenizer, row)
        clear_v8_cache(model)
        res = rollout(model, tokenizer, row, max_cap, sampling=None, copies=1, prompt=p_text)[0]
        recs_short.append(derive_at_cap(row, res, tokenizer, short_cap))
        recs_long.append(derive_at_cap(row, res, tokenizer, max_cap))
        if idx % 32 == 0 or idx == len(rows):
            a_s = sum(r["correct"] for r in recs_short) / len(recs_short)
            a_l = sum(r["correct"] for r in recs_long) / len(recs_long)
            med = median([r["thinking_tokens"] for r in recs_long])
            print(
                f"  [{label:12s} {idx:3d}/{len(rows)}] "
                f"acc@{short_cap}={a_s*100:5.1f}% acc@{max_cap}={a_l*100:5.1f}% "
                f"med_think={med:6.1f} t={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
    return recs_short, recs_long


def main():
    parser = argparse.ArgumentParser(description="Phase v8b-0: Zero-Train Gate Scale Sweep")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/v8-confirm-3seed/seed-123/v8-static/checkpoint"),
    )
    parser.add_argument("--data-dir", type=Path, default=Path("runs/latent-pilot-v6/data"))
    parser.add_argument("--output", type=Path, default=Path("runs/v8b-0-alpha-sweep"))
    parser.add_argument("--alphas", type=str, default="0.50,0.70,0.85,1.00")
    parser.add_argument("--include-b0", action="store_true", default=True)
    parser.add_argument("--no-b0", dest="include_b0", action="store_false")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit for quick smoke test")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    dev_rows = read_rows(args.data_dir / "grpo_validation.jsonl")
    if args.limit > 0:
        dev_rows = dev_rows[:args.limit]
    alphas = [float(x.strip()) for x in args.alphas.split(",") if x.strip()]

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

    attach_v8(model, layers=V8_DEFAULT_LAYERS, num_slots=8, num_loops=0, rank=32)
    load_v8(model, args.checkpoint)

    report = {
        "checkpoint": str(args.checkpoint),
        "n_dev": len(dev_rows),
        "alphas": alphas,
        "results": {},
    }

    if args.include_b0:
        print("=== Evaluating b0 (alpha=0.00) on grpo_validation ===", flush=True)
        with bypass_v8(model):
            r1024, r2048 = eval_dual_cap(model, tokenizer, dev_rows, label="b0", max_cap=2048, short_cap=1024)
        write_rows(args.output / "dev-b0-cap1024.jsonl", r1024)
        write_rows(args.output / "dev-b0-cap2048.jsonl", r2048)
        report["results"]["b0"] = {
            "alpha": 0.0,
            "cap1024": summarize_records(r1024),
            "cap2048": summarize_records(r2048),
        }

    for alpha in alphas:
        tag = f"alpha-{alpha:.2f}"
        print(f"\n=== Evaluating v8-static {tag} on grpo_validation ===", flush=True)
        set_v8_gate_scale(model, alpha)
        r1024, r2048 = eval_dual_cap(model, tokenizer, dev_rows, label=tag, max_cap=2048, short_cap=1024)
        write_rows(args.output / f"dev-{tag}-cap1024.jsonl", r1024)
        write_rows(args.output / f"dev-{tag}-cap2048.jsonl", r2048)
        report["results"][tag] = {
            "alpha": alpha,
            "cap1024": summarize_records(r1024),
            "cap2048": summarize_records(r2048),
        }

    detach_v8(model)
    write_json(args.output / "report.json", report)

    print("\n=== Phase v8b-0 Zero-Train Alpha Sweep Summary (grpo_validation) ===")
    print(f"{'Setting':12s} | {'Acc@1024':>8s} | {'Acc@2048':>8s} | {'Tok/OK@2k':>9s} | {'MedTok':>6s} | {'p95@2k':>7s} | {'Cap1k':>5s} | {'Cap2k':>5s} | {'Inv':>3s}")
    print("-" * 86)
    for name, sec in report["results"].items():
        s1, s2 = sec["cap1024"], sec["cap2048"]
        tok_ok = f"{s2['tokens_per_correct']:.1f}" if s2["tokens_per_correct"] is not None else "n/a"
        print(
            f"{name:12s} | {s1['accuracy']*100:7.2f}% | {s2['accuracy']*100:7.2f}% | {tok_ok:>9s} | "
            f"{s2['median_thinking_tokens']:6.1f} | {s2['p95_seconds']:6.2f}s | {s1['cap_hits']:5d} | "
            f"{s2['cap_hits']:5d} | {s2['invalid_thinking']:3d}"
        )


if __name__ == "__main__":
    main()
