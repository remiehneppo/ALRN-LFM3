"""v8 Step 0: Difficulty Calibration Probe on frozen b0 (LFM3-1.7B).

Measures per-task accuracy, mixed-group rate (1..G-1 correct out of G rollouts),
token-cap rate, and median thinking tokens so GRPO trains strictly in the
high-signal difficulty zone (30%-70% baseline accuracy).
"""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..common import read_rows, write_json, write_rows
from .scoring import rollout

MODEL_ID = "LiquidAI/LFM3-1.7B"
REVISION = "1da06bec6a819da10b54c67e5c90972b46d81871"
SAMPLING = {"temperature": 0.8, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.0}


def stratified_sample(rows, per_group, key_fn):
    buckets = defaultdict(list)
    for row in rows:
        buckets[key_fn(row)].append(row)
    selected = []
    for key in sorted(buckets):
        selected.extend(buckets[key][:per_group])
    return selected


def summarize(records, copies):
    by_group = defaultdict(list)
    for rec in records:
        by_group[rec["group"]].append(rec)

    def _agg(items):
        n = len(items)
        if n == 0:
            return {}
        total_rollouts = n * copies
        correct_rollouts = sum(r["correct_count"] for r in items)
        mixed = sum(1 for r in items if 0 < r["correct_count"] < copies)
        all_right = sum(1 for r in items if r["correct_count"] == copies)
        all_wrong = sum(1 for r in items if r["correct_count"] == 0)
        cap_hits = sum(r["cap_count"] for r in items)
        invalid_think = sum(r["invalid_thinking_count"] for r in items)
        thinks = [t for r in items for t in r["thinking_tokens"]]
        return {
            "problems": n,
            "accuracy": correct_rollouts / total_rollouts,
            "mixed_groups": mixed,
            "mixed_rate": mixed / n,
            "all_right": all_right,
            "all_wrong": all_wrong,
            "cap_rate": cap_hits / total_rollouts,
            "invalid_thinking_rate": invalid_think / total_rollouts,
            "median_thinking_tokens": float(median(thinks)) if thinks else 0.0,
            "mean_seconds_per_problem": sum(r["seconds"] for r in items) / n,
        }

    return {
        "overall": _agg(records),
        "by_group": {k: _agg(by_group[k]) for k in sorted(by_group)},
    }


def main():
    parser = argparse.ArgumentParser(description="v8 b0 Difficulty Calibration Probe")
    parser.add_argument("--data-dir", type=Path, default=Path("runs/latent-pilot-v6/data"))
    parser.add_argument("--output", type=Path, default=Path("runs/v8-calibrate-01"))
    parser.add_argument("--bbh-per-task", type=int, default=5)
    parser.add_argument("--ood-per-bucket", type=int, default=10)
    parser.add_argument("--copies", type=int, default=4)
    parser.add_argument("--cap", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)

    bbh_all = read_rows(args.data_dir / "bbh.jsonl")
    ood_all = read_rows(args.data_dir / "ood.jsonl")

    bbh_rows = stratified_sample(bbh_all, args.bbh_per_task, lambda r: r["task"])
    ood_rows = stratified_sample(ood_all, args.ood_per_bucket, lambda r: f"{r['family']}_d{r['depth']}")

    probe_rows = []
    for r in bbh_rows:
        probe_rows.append({**r, "_group": f"bbh:{r['task']}"})
    for r in ood_rows:
        # Use multi_prompt for unassisted multi-hop reasoning.
        probe_rows.append({**r, "prompt": r["multi_prompt"], "_group": f"ood:{r['family']}_d{r['depth']}"})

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

    records = []
    t0 = time.perf_counter()
    for idx, row in enumerate(probe_rows, 1):
        results = rollout(model, tokenizer, row, args.cap, sampling=SAMPLING, copies=args.copies)
        rec = {
            "id": row["id"],
            "family": row["family"],
            "group": row["_group"],
            "correct_count": sum(int(x["correct"]) for x in results),
            "cap_count": sum(int(x["stop_reason"] == "token_cap") for x in results),
            "invalid_thinking_count": sum(int(x["format_status"] == "invalid_thinking") for x in results),
            "thinking_tokens": [x["thinking_tokens"] for x in results],
            "seconds": results[0]["seconds"] if results else 0.0,
        }
        records.append(rec)
        if idx % 10 == 0 or idx == len(probe_rows):
            elapsed = time.perf_counter() - t0
            mixed_so_far = sum(1 for r in records if 0 < r["correct_count"] < args.copies)
            print(f"[{idx}/{len(probe_rows)}] elapsed={elapsed:.1f}s mixed={mixed_so_far}/{idx} ({100*mixed_so_far/idx:.1f}%)", flush=True)

    write_rows(args.output / "probe.jsonl", records)
    report = {
        "model": MODEL_ID,
        "revision": REVISION,
        "copies": args.copies,
        "cap": args.cap,
        "seed": args.seed,
        "total_seconds": time.perf_counter() - t0,
        **summarize(records, args.copies),
    }
    write_json(args.output / "report.json", report)
    print("\n=== Difficulty Calibration Summary ===")
    for group, stats in report["by_group"].items():
        print(
            f"  {group:38s} acc={stats['accuracy']*100:5.1f}%  "
            f"mixed={stats['mixed_groups']:2d}/{stats['problems']:2d} ({stats['mixed_rate']*100:4.1f}%)  "
            f"cap={stats['cap_rate']*100:4.1f}%  med_tok={stats['median_thinking_tokens']:6.1f}"
        )


if __name__ == "__main__":
    main()
