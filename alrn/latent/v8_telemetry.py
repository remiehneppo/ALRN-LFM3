"""Telemetry JSONL aggregation and alerting CLI for v8-static deployment."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import sys

import numpy as np

from ..common import read_rows, write_json


def summarize_telemetry(records: list[dict]) -> dict:
    """Aggregate route counts, cap hits, invalid_thinking, latency, and daily breakdowns."""
    n = len(records)
    if n == 0:
        return {
            "total_requests": 0,
            "by_route": {},
            "by_domain": {},
            "by_day": {},
            "cap_hits": 0,
            "cap_hit_rate": 0.0,
            "invalid_thinking": 0,
            "invalid_thinking_rate": 0.0,
            "tokens_summary": {},
            "latency_seconds": {},
            "alerts": [],
        }

    by_route_cnt = Counter(r.get("route", "unknown") for r in records)
    by_domain_cnt = Counter(r.get("domain", "unknown") for r in records)
    by_day_recs = defaultdict(list)
    for r in records:
        day = str(r.get("timestamp_utc", "unknown"))[:10]
        by_day_recs[day].append(r)

    cap_hits = sum(r.get("stop_reason") == "token_cap" for r in records)
    inv_think = sum(r.get("format_status") == "invalid_thinking" for r in records)
    think_toks = [int(r.get("thinking_tokens", 0)) for r in records]
    tot_toks = [int(r.get("total_completion_tokens", 0)) for r in records]
    secs = sorted(float(r.get("seconds", 0.0)) for r in records)

    by_day = {}
    for day in sorted(by_day_recs):
        items = by_day_recs[day]
        by_day[day] = {
            "requests": len(items),
            "v8_static": sum(x.get("route") == "v8_static" for x in items),
            "b0_bypass": sum(x.get("route") == "b0_bypass" for x in items),
            "cap_hits": sum(x.get("stop_reason") == "token_cap" for x in items),
            "invalid_thinking": sum(x.get("format_status") == "invalid_thinking" for x in items),
        }

    cap_hit_rate = cap_hits / n
    inv_rate = inv_think / n
    alerts = []
    if inv_think > 0:
        alerts.append(f"ALERT: invalid_thinking detected ({inv_think}/{n}, {inv_rate*100:.2f}%)")
    if cap_hit_rate > 0.10:
        alerts.append(f"ALERT: high cap_hit_rate ({cap_hits}/{n}, {cap_hit_rate*100:.2f}% > 10%)")

    return {
        "total_requests": n,
        "by_route": {
            k: {"count": v, "pct": v / n}
            for k, v in sorted(by_route_cnt.items())
        },
        "by_domain": dict(sorted(by_domain_cnt.items())),
        "by_day": by_day,
        "cap_hits": cap_hits,
        "cap_hit_rate": cap_hit_rate,
        "invalid_thinking": inv_think,
        "invalid_thinking_rate": inv_rate,
        "tokens_summary": {
            "median_thinking_tokens": float(median(think_toks)),
            "median_total_completion_tokens": float(median(tot_toks)),
            "p95_total_completion_tokens": float(np.percentile(tot_toks, 95)),
        },
        "latency_seconds": {
            "mean": float(np.mean(secs)),
            "p50": float(np.percentile(secs, 50)),
            "p95": float(np.percentile(secs, 95)),
        },
        "alerts": alerts,
    }


def load_telemetry_summary(log_path: Path | None) -> dict:
    if log_path is None or not log_path.is_file():
        return summarize_telemetry([])
    return summarize_telemetry(read_rows(log_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True, help="JSONL telemetry file")
    parser.add_argument("--json", action="store_true", help="Print full JSON summary")
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON summary file")
    args = parser.parse_args()

    summary = load_telemetry_summary(args.log)
    if args.out is not None:
        write_json(args.out, summary)
    if args.json:
        import json
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        n = summary["total_requests"]
        print(f"Telemetry requests: {n}")
        if n:
            print("  Routes:", summary["by_route"])
            print("  Domains:", summary["by_domain"])
            print(
                f"  Cap hits: {summary['cap_hits']}/{n} ({summary['cap_hit_rate']*100:.1f}%) | "
                f"Invalid thinking: {summary['invalid_thinking']}/{n}"
            )
            ts = summary["tokens_summary"]
            ls = summary["latency_seconds"]
            print(
                f"  Tokens: med_think={ts['median_thinking_tokens']:.1f} med_tot={ts['median_total_completion_tokens']:.1f} "
                f"p95_tot={ts['p95_total_completion_tokens']:.1f} | "
                f"Latency: p50={ls['p50']:.2f}s p95={ls['p95']:.2f}s"
            )
            for a in summary["alerts"]:
                print(" ", a, file=sys.stderr)


if __name__ == "__main__":
    main()
