"""Bước 3b: Multi-Seed Confirmation (seeds 42, 123, 2026) for v8-static & v8-recurrent.

Trains seeds 123 and 2026 (reusing completed seed-42 checkpoints) with the exact same
128-group GRPO schedule, then evaluates all 3 seeds on:
  - 100 Holdout problems (OOD pointer d5/d6 + OOD state d5/d6 + BBH holdout)
  - 400 Zero-Shot unseen math problems (full 200 GSM8K + full 200 SVAMP)
and computes multi-seed paired bootstrap 95% CIs (resampling problems while keeping all
3 seeds of each problem together).
"""

import argparse
import gc
from pathlib import Path
from statistics import median
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..common import read_rows, write_json, write_rows
from .v8_grpo import (
    MODEL_ID,
    REVISION,
    evaluate_branch,
    summarize_eval,
    train_branch,
)
from .v8_scratchpad import (
    V8_DEFAULT_LAYERS,
    attach_v8,
    detach_v8,
    load_v8,
)
from .v8_transfer import eval_split

SEEDS = (42, 123, 2026)


def multi_seed_paired(left_by_seed, right_by_seed, *, draws=5000, seed=42):
    """Paired bootstrap across problems, averaging paired deltas across seeds per problem."""
    seeds = sorted(left_by_seed.keys())
    left_maps = {s: {r["id"]: r for r in left_by_seed[s]} for s in seeds}
    right_maps = {s: {r["id"]: r for r in right_by_seed[s]} for s in seeds}
    ids = sorted(left_maps[seeds[0]].keys())

    acc_deltas = np.array([
        np.mean([int(left_maps[s][i]["correct"]) - int(right_maps[s][i]["correct"]) for s in seeds])
        for i in ids
    ], dtype=np.float64)
    tok_deltas = np.array([
        np.mean([
            left_maps[s][i].get("total_completion_tokens", left_maps[s][i].get("output_tokens", 0))
            - right_maps[s][i].get("total_completion_tokens", right_maps[s][i].get("output_tokens", 0))
            for s in seeds
        ])
        for i in ids
    ], dtype=np.float64)
    sec_deltas = np.array([
        np.mean([left_maps[s][i]["seconds"] - right_maps[s][i]["seconds"] for s in seeds])
        for i in ids
    ], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(len(ids), size=(draws, len(ids)))
    per_seed_acc = {
        str(s): float(np.mean([int(left_maps[s][i]["correct"]) - int(right_maps[s][i]["correct"]) for i in ids]))
        for s in seeds
    }
    return {
        "n_problems": len(ids),
        "n_seeds": len(seeds),
        "acc_diff": float(acc_deltas.mean()),
        "acc_ci95": np.quantile(acc_deltas[idx].mean(axis=1), [0.025, 0.975]).tolist(),
        "per_seed_acc_diff": per_seed_acc,
        "tok_diff": float(tok_deltas.mean()),
        "tok_ci95": np.quantile(tok_deltas[idx].mean(axis=1), [0.025, 0.975]).tolist(),
        "sec_diff": float(sec_deltas.mean()),
        "sec_ci95": np.quantile(sec_deltas[idx].mean(axis=1), [0.025, 0.975]).tolist(),
    }


def agg_multi_seed(rows_by_seed):
    all_rows = [r for s in sorted(rows_by_seed) for r in rows_by_seed[s]]
    n = len(all_rows)
    nc = sum(r["correct"] for r in all_rows)
    tot = sum(r.get("total_completion_tokens", r.get("output_tokens", 0)) for r in all_rows)
    secs = sorted(r["seconds"] for r in all_rows)
    per_seed = {
        str(s): {
            "accuracy": sum(r["correct"] for r in rows_by_seed[s]) / len(rows_by_seed[s]),
            "median_thinking_tokens": float(median([r["thinking_tokens"] for r in rows_by_seed[s]])),
            "median_total_completion_tokens": float(median([r.get("total_completion_tokens", r.get("output_tokens", 0)) for r in rows_by_seed[s]])),
            "p50_seconds": float(np.percentile([r["seconds"] for r in rows_by_seed[s]], 50)),
            "p95_seconds": float(np.percentile([r["seconds"] for r in rows_by_seed[s]], 95)),
            "cap_hits": sum(r["stop_reason"] == "token_cap" for r in rows_by_seed[s]),
            "invalid_thinking": sum(r["format_status"] == "invalid_thinking" for r in rows_by_seed[s]),
        }
        for s in sorted(rows_by_seed)
    }
    return {
        "n_total": n,
        "accuracy": nc / n,
        "tokens_per_correct": float(tot / nc) if nc else None,
        "median_thinking_tokens": float(median([r["thinking_tokens"] for r in all_rows])),
        "median_total_completion_tokens": float(median([r.get("total_completion_tokens", r.get("output_tokens", 0)) for r in all_rows])),
        "mean_seconds": float(np.mean(secs)),
        "p50_seconds": float(np.percentile(secs, 50)),
        "p95_seconds": float(np.percentile(secs, 95)),
        "cap_hits": sum(r["stop_reason"] == "token_cap" for r in all_rows),
        "invalid_thinking": sum(r["format_status"] == "invalid_thinking" for r in all_rows),
        "per_seed": per_seed,
    }


def main():
    parser = argparse.ArgumentParser(description="Bước 3b: 3-Seed Confirmation for v8 GRPO")
    parser.add_argument("--seed42-source", type=Path, default=Path("runs/v8-grpo-killtest-seed42"))
    parser.add_argument("--data-dir", type=Path, default=Path("runs/latent-pilot-v6/data"))
    parser.add_argument("--output", type=Path, default=Path("runs/v8-confirm-3seed"))
    parser.add_argument("--cap", type=int, default=1024)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    train_rows = read_rows(args.seed42_source / "train-split.jsonl")
    holdout_rows = read_rows(args.seed42_source / "eval-split.jsonl")
    gsm_all = read_rows(args.data_dir / "gsm_test.jsonl")  # full 200
    svamp_all = read_rows(args.data_dir / "svamp.jsonl")   # full 200
    math_rows = gsm_all + svamp_all  # full 400 zero-shot math problems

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

    # 1. Baseline b0 (deterministic greedy — identical across seeds).
    b0_holdout_path = args.seed42_source / "eval-b0.jsonl"
    b0_holdout = read_rows(b0_holdout_path)
    b0_math_path = args.output / "transfer-b0-400.jsonl"
    if b0_math_path.exists():
        b0_math = read_rows(b0_math_path)
    else:
        print("=== Evaluating b0 on full 400 Zero-Shot Math (200 GSM8K + 200 SVAMP) ===", flush=True)
        b0_math, _ = eval_split(model, tokenizer, math_rows, branch_name="b0-400", cap=args.cap, out_dir=args.output)

    holdout_res = {"v8-static": {}, "v8-recurrent": {}}
    math_res = {"v8-static": {}, "v8-recurrent": {}}
    train_meta = {"v8-static": {}, "v8-recurrent": {}}

    for seed in SEEDS:
        seed_dir = args.output / f"seed-{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        for bname, loops in (("v8-static", 0), ("v8-recurrent", 2)):
            # Resolve or train checkpoint.
            if seed == 42:
                ckpt_dir = args.seed42_source / bname / "checkpoint"
                holdout_existing = args.seed42_source / f"eval-{bname}.jsonl"
            else:
                ckpt_dir = seed_dir / bname / "checkpoint"
                holdout_existing = seed_dir / f"eval-{bname}.jsonl"

            if not (ckpt_dir / "v8_scratchpad.safetensors").exists():
                print(f"\n=== Training {bname} (seed={seed}) ===", flush=True)
                torch.cuda.reset_peak_memory_stats()
                ckpt_dir, tinfo = train_branch(
                    model, tokenizer, train_rows,
                    branch_name=bname, num_slots=8, num_loops=loops, rank=32,
                    group_size=4, cap=args.cap, penalty_start=64, length_penalty=0.35,
                    kl_beta=0.02, body_lr=5e-4, gate_lr=5e-3, seed=seed, out_dir=seed_dir,
                )
                train_meta[bname][str(seed)] = tinfo
            else:
                print(f"\n=== Reusing checkpoint {ckpt_dir} ===", flush=True)
                detach_v8(model)
                attach_v8(model, layers=V8_DEFAULT_LAYERS, num_slots=8, num_loops=loops, rank=32)
                load_v8(model, ckpt_dir)

            # Eval 100 holdout
            if holdout_existing.exists():
                holdout_res[bname][seed] = read_rows(holdout_existing)
            else:
                holdout_res[bname][seed] = evaluate_branch(
                    model, tokenizer, holdout_rows, branch_name=bname, cap=args.cap, out_dir=seed_dir,
                )

            # Eval full 400 zero-shot math
            math_out_file = seed_dir / f"transfer-{bname}-400.jsonl"
            if math_out_file.exists():
                math_res[bname][seed] = read_rows(math_out_file)
            else:
                print(f"=== Evaluating {bname} (seed={seed}) on 400 Zero-Shot Math ===", flush=True)
                recs_m, _ = eval_split(
                    model, tokenizer, math_rows, branch_name=f"{bname}-400", cap=args.cap, out_dir=seed_dir,
                )
                math_res[bname][seed] = recs_m

            gc.collect()
            torch.cuda.empty_cache()

    b0_h_map = {s: b0_holdout for s in SEEDS}
    b0_m_map = {s: b0_math for s in SEEDS}

    # Also compute per-family (gsm8k 200 vs svamp 200) multi-seed stats!
    def _filter_fam(by_seed, fam):
        return {s: [r for r in rows if r["family"] == fam] for s, rows in by_seed.items()}

    report = {
        "seeds": list(SEEDS),
        "train": train_meta,
        "holdout_100": {
            "b0": agg_multi_seed({42: b0_holdout}),
            "v8-static": agg_multi_seed(holdout_res["v8-static"]),
            "v8-recurrent": agg_multi_seed(holdout_res["v8-recurrent"]),
            "paired": {
                "static_vs_b0": multi_seed_paired(holdout_res["v8-static"], b0_h_map),
                "recurrent_vs_b0": multi_seed_paired(holdout_res["v8-recurrent"], b0_h_map),
                "recurrent_vs_static": multi_seed_paired(holdout_res["v8-recurrent"], holdout_res["v8-static"]),
            },
        },
        "zero_shot_math_400": {
            "b0": agg_multi_seed({42: b0_math}),
            "v8-static": agg_multi_seed(math_res["v8-static"]),
            "v8-recurrent": agg_multi_seed(math_res["v8-recurrent"]),
            "paired": {
                "static_vs_b0": multi_seed_paired(math_res["v8-static"], b0_m_map),
                "recurrent_vs_b0": multi_seed_paired(math_res["v8-recurrent"], b0_m_map),
                "recurrent_vs_static": multi_seed_paired(math_res["v8-recurrent"], math_res["v8-static"]),
            },
            "by_family": {
                fam: {
                    "b0": agg_multi_seed({42: [r for r in b0_math if r["family"] == fam]}),
                    "v8-static": agg_multi_seed(_filter_fam(math_res["v8-static"], fam)),
                    "v8-recurrent": agg_multi_seed(_filter_fam(math_res["v8-recurrent"], fam)),
                    "static_vs_b0": multi_seed_paired(_filter_fam(math_res["v8-static"], fam), _filter_fam(b0_m_map, fam)),
                    "recurrent_vs_b0": multi_seed_paired(_filter_fam(math_res["v8-recurrent"], fam), _filter_fam(b0_m_map, fam)),
                }
                for fam in ("gsm8k", "svamp")
            },
        },
    }
    write_json(args.output / "report.json", report)
    print("\n=== Bước 3b (3-Seed Confirmation) Complete ===")
    for sec_name in ("holdout_100", "zero_shot_math_400"):
        print(f"  [{sec_name}]")
        for b in ("b0", "v8-static", "v8-recurrent"):
            s = report[sec_name][b]
            print(
                f"    {b:14s} acc={s['accuracy']*100:5.2f}%  med_tot={s['median_total_completion_tokens']:6.1f}  "
                f"p50={s['p50_seconds']:.2f}s  p95={s['p95_seconds']:.2f}s  inv={s['invalid_thinking']}  cap={s['cap_hits']}"
            )


if __name__ == "__main__":
    main()
