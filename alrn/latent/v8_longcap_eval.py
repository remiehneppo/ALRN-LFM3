"""Evaluate cap-hit Math-400 problems at cap=2048 and cap=4096 without retraining.

Because greedy decoding (`do_sample=False`) is prefix-deterministic, any problem that
already reached EOS within cap=1024 produces the exact same completion at cap=2048 and
cap=4096. Re-running only the cap-hit problems (61 for b0, 3 across 3 seeds for v8-static)
at cap=4096 yields exact accuracy, token counts, and cap-hit rates for all 400 problems
at cap=1024, cap=2048, and cap=4096.
"""

import argparse
from pathlib import Path
from statistics import median
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..common import read_rows, write_json, write_rows
from .scoring import render_problem, rollout, verify_completion
from .v8_confirm_3seed import SEEDS, agg_multi_seed, multi_seed_paired
from .v8_grpo import MODEL_ID, REVISION
from .v8_scratchpad import V8_DEFAULT_LAYERS, attach_v8, clear_v8_cache, detach_v8, load_v8


def derive_at_cap(row, full_res, tokenizer, target_cap: int):
    """Derive exact greedy result at `target_cap` from a `cap=4096` greedy rollout."""
    comp_ids = full_res["completion_ids"]
    if len(comp_ids) <= target_cap:
        return {
            "id": row["id"],
            "family": row["family"],
            "correct": bool(full_res["correct"]),
            "answer": full_res["answer"],
            "expected": row["answer"],
            "thinking_tokens": int(full_res["thinking_tokens"]),
            "total_completion_tokens": int(full_res["output_tokens"]),
            "format_status": full_res["format_status"],
            "stop_reason": full_res["stop_reason"],
            "seconds": float(full_res["seconds"]),
        }
    trunc = comp_ids[:target_cap]
    ver = verify_completion(tokenizer, trunc, row, target_cap)
    est_sec = float(full_res["seconds"]) * (target_cap / max(1, len(comp_ids)))
    return {
        "id": row["id"],
        "family": row["family"],
        "correct": bool(ver["correct"]),
        "answer": ver["answer"],
        "expected": row["answer"],
        "thinking_tokens": int(ver["thinking_tokens"]),
        "total_completion_tokens": int(ver["output_tokens"]),
        "format_status": ver["format_status"],
        "stop_reason": ver["stop_reason"],
        "seconds": est_sec,
    }


def main():
    parser = argparse.ArgumentParser(description="Long-cap (2048 / 4096) evaluation on Math-400 cap-hit cases")
    parser.add_argument("--confirm-dir", type=Path, default=Path("runs/v8-confirm-3seed"))
    parser.add_argument("--seed42-source", type=Path, default=Path("runs/v8-grpo-killtest-seed42"))
    parser.add_argument("--data-dir", type=Path, default=Path("runs/latent-pilot-v6/data"))
    parser.add_argument("--output", type=Path, default=Path("runs/v8-longcap-4096"))
    parser.add_argument("--max-cap", type=int, default=4096)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    math_rows = read_rows(args.data_dir / "gsm_test.jsonl") + read_rows(args.data_dir / "svamp.jsonl")
    row_by_id = {r["id"]: r for r in math_rows}

    b0_1024 = read_rows(args.confirm_dir / "transfer-b0-400.jsonl")
    static_1024 = {
        s: read_rows(args.confirm_dir / f"seed-{s}" / "transfer-v8-static-400.jsonl")
        for s in SEEDS
    }

    b0_cap_ids = [r["id"] for r in b0_1024 if r["stop_reason"] == "token_cap"]
    static_cap_ids = {
        s: [r["id"] for r in static_1024[s] if r["stop_reason"] == "token_cap"]
        for s in SEEDS
    }
    print(f"Cap-hit counts at 1024: b0={len(b0_cap_ids)}, v8-static={ {s: len(v) for s, v in static_cap_ids.items()} }", flush=True)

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

    # 1. Re-run b0 cap-hit problems at max_cap=4096.
    b0_updates_2048, b0_updates_4096 = {}, {}
    t0 = time.perf_counter()
    print(f"=== Running b0 on {len(b0_cap_ids)} cap-hit problems at cap={args.max_cap} ===", flush=True)
    for idx, cid in enumerate(b0_cap_ids, 1):
        row = row_by_id[cid]
        res = rollout(model, tokenizer, row, args.max_cap, sampling=None, copies=1)[0]
        b0_updates_2048[cid] = derive_at_cap(row, res, tokenizer, 2048)
        b0_updates_4096[cid] = derive_at_cap(row, res, tokenizer, 4096)
        if idx % 10 == 0 or idx == len(b0_cap_ids):
            c2 = sum(x["correct"] for x in b0_updates_2048.values())
            c4 = sum(x["correct"] for x in b0_updates_4096.values())
            print(f"  [b0 {idx:2d}/{len(b0_cap_ids)}] recovered@2048={c2} recovered@4096={c4} t={time.perf_counter()-t0:.1f}s", flush=True)

    b0_by_cap = {
        1024: b0_1024,
        2048: [b0_updates_2048.get(r["id"], r) for r in b0_1024],
        4096: [b0_updates_4096.get(r["id"], r) for r in b0_1024],
    }
    write_rows(args.output / "b0-cap2048.jsonl", b0_by_cap[2048])
    write_rows(args.output / "b0-cap4096.jsonl", b0_by_cap[4096])

    # 2. Re-run v8-static cap-hit problems (only 3 total across all 3 seeds!).
    static_by_cap = {1024: static_1024, 2048: {}, 4096: {}}
    for s in SEEDS:
        cids = static_cap_ids[s]
        if not cids:
            static_by_cap[2048][s] = static_1024[s]
            static_by_cap[4096][s] = static_1024[s]
            continue
        ckpt = (args.seed42_source / "v8-static" / "checkpoint") if s == 42 else (args.confirm_dir / f"seed-{s}" / "v8-static" / "checkpoint")
        detach_v8(model)
        attach_v8(model, layers=V8_DEFAULT_LAYERS, num_slots=8, num_loops=0, rank=32)
        load_v8(model, ckpt)
        u2, u4 = {}, {}
        print(f"=== Running v8-static (seed={s}) on {len(cids)} cap-hit problems at cap={args.max_cap} ===", flush=True)
        for cid in cids:
            row = row_by_id[cid]
            clear_v8_cache(model)
            res = rollout(model, tokenizer, row, args.max_cap, sampling=None, copies=1)[0]
            u2[cid] = derive_at_cap(row, res, tokenizer, 2048)
            u4[cid] = derive_at_cap(row, res, tokenizer, 4096)
        static_by_cap[2048][s] = [u2.get(r["id"], r) for r in static_1024[s]]
        static_by_cap[4096][s] = [u4.get(r["id"], r) for r in static_1024[s]]
        write_rows(args.output / f"v8-static-seed{s}-cap2048.jsonl", static_by_cap[2048][s])
        write_rows(args.output / f"v8-static-seed{s}-cap4096.jsonl", static_by_cap[4096][s])

    # 3. Compute paired multi-seed summaries across all 3 caps (1024, 2048, 4096).
    report = {
        "recovered_b0_from_61_caps": {
            "at_2048": sum(x["correct"] for x in b0_updates_2048.values()),
            "at_4096": sum(x["correct"] for x in b0_updates_4096.values()),
            "still_cap_at_2048": sum(x["stop_reason"] == "token_cap" for x in b0_updates_2048.values()),
            "still_cap_at_4096": sum(x["stop_reason"] == "token_cap" for x in b0_updates_4096.values()),
        },
        "by_cap": {},
    }

    def _filter(by_seed, fam):
        return {s: [r for r in rows if r["family"] == fam] for s, rows in by_seed.items()}

    for cap in (1024, 2048, 4096):
        b0_map = {s: b0_by_cap[cap] for s in SEEDS}
        st_map = static_by_cap[cap]
        report["by_cap"][str(cap)] = {
            "b0": agg_multi_seed({42: b0_by_cap[cap]}),
            "v8-static": agg_multi_seed(st_map),
            "static_vs_b0": multi_seed_paired(st_map, b0_map),
            "by_family": {
                fam: {
                    "b0": agg_multi_seed({42: [r for r in b0_by_cap[cap] if r["family"] == fam]}),
                    "v8-static": agg_multi_seed(_filter(st_map, fam)),
                    "static_vs_b0": multi_seed_paired(_filter(st_map, fam), _filter(b0_map, fam)),
                }
                for fam in ("gsm8k", "svamp")
            },
        }

    write_json(args.output / "report.json", report)
    print("\n=== Long-Cap Evaluation Summary (Math 400: 200 GSM8K + 200 SVAMP) ===")
    print("  b0 recovered from 61 cap-hits:", report["recovered_b0_from_61_caps"])
    for cap in ("1024", "2048", "4096"):
        sec = report["by_cap"][cap]
        b0s, sts, p = sec["b0"], sec["v8-static"], sec["static_vs_b0"]
        print(
            f"  cap={cap}: b0={b0s['accuracy']*100:5.2f}% (cap={b0s['cap_hits']:2d}, tok/ok={b0s['tokens_per_correct']:5.1f}, p95={b0s['p95_seconds']:5.2f}s) | "
            f"v8-static={sts['accuracy']*100:5.2f}% (cap={sts['cap_hits']:2d}, tok/ok={sts['tokens_per_correct']:5.1f}, p95={sts['p95_seconds']:5.2f}s) | "
            f"diff={p['acc_diff']*100:+5.2f}% CI=[{p['acc_ci95'][0]*100:+.2f}%, {p['acc_ci95'][1]*100:+.2f}%]"
        )


if __name__ == "__main__":
    main()
