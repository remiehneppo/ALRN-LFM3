from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
import torch

from ..common import read_json, read_rows, write_json
from ..data import tokenizer_for
from ..model import environment, get_router, load_adapter, load_model, record_router_decisions, require_gpu, set_active_loops, set_knockout, set_use_router
from .data import split_rows
from .phase1 import _summarize_routed, free_metrics, journal, load_verified_selection, variants_for
from .runtime import provenance
from .scoring import paired, rollout


def _stratified_ood(rows, per_stratum):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["family"], row["depth"]].append(row)
    return [row for key in sorted(buckets) for row in buckets[key][:per_stratum]]


def _cot_row(row, result, split_name):
    return {
        "id": row["id"],
        "split": split_name,
        "family": row["family"],
        "depth": row.get("depth"),
        **result,
    }


def _paired_metric_ci(left_map, right_map, keys, field, draws, seed):
    by_case = defaultdict(list)
    for k in keys:
        by_case[k[1]].append(float(left_map[k][field]) - float(right_map[k][field]))
    case_ids = sorted(by_case)
    means = np.asarray([sum(by_case[cid]) / len(by_case[cid]) for cid in case_ids], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(means), size=(draws, len(means)))
    samples = means[idx].mean(axis=1)
    return {
        "mean_diff": float(means.mean()),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
        "cases": len(means),
    }


def _summary_for_keys(cfg, left_map, right_map, keys):
    left_think = [left_map[k]["thinking_tokens"] for k in keys]
    right_think = [right_map[k]["thinking_tokens"] for k in keys]
    base_med = median(right_think)
    left_med = median(left_think)
    reduction = (1.0 - left_med / base_med) if base_med else None
    draws = int(cfg["bootstrap_draws"])
    seed = int(cfg["data_seed"])
    return {
        "n": len(keys),
        "left_median_thinking": left_med,
        "right_median_thinking": base_med,
        "thinking_reduction": reduction,
        "median_paired_thinking_diff": median(left_map[k]["thinking_tokens"] - right_map[k]["thinking_tokens"] for k in keys),
        "paired_thinking_mean_ci": _paired_metric_ci(left_map, right_map, keys, "thinking_tokens", draws, seed),
        "left_median_seconds": median(left_map[k]["seconds"] for k in keys),
        "right_median_seconds": median(right_map[k]["seconds"] for k in keys),
        "median_paired_seconds_diff": median(left_map[k]["seconds"] - right_map[k]["seconds"] for k in keys),
        "paired_seconds_mean_ci": _paired_metric_ci(left_map, right_map, keys, "seconds", draws, seed),
    }


def compare_cot(cfg, left_map, right_map):
    if left_map.keys() != right_map.keys() or not left_map:
        raise ValueError("Mismatched paired CoT evaluation keys")
    acc = paired(left_map, right_map, "correct", cfg["bootstrap_draws"], cfg["data_seed"])
    both = [k for k in sorted(left_map) if left_map[k]["correct"] and right_map[k]["correct"]]
    cohort = _summary_for_keys(cfg, left_map, right_map, both) if both else {"n": 0, "thinking_reduction": None}
    all_cases = _summary_for_keys(cfg, left_map, right_map, sorted(left_map))
    return {
        "accuracy": acc,
        "wins": sum(left_map[k]["correct"] and not right_map[k]["correct"] for k in left_map),
        "losses": sum(right_map[k]["correct"] and not left_map[k]["correct"] for k in left_map),
        "both_correct": cohort,
        "all_cases": all_cases,
    }


def _mode_variant_and_ko(mode):
    if mode == "b0":
        return "b0", "full"
    if mode.startswith("knockout_"):
        return mode[len("knockout_"):], "identity"
    if mode == "zero":
        raise ValueError("Use knockout or specific variant for CoT eval")
    return mode, "full"


def _load_b0_from(b0_root, seed, split_name, rows, cap):
    b0_dir = Path(b0_root) / "b0"
    src_dir = b0_dir / str(seed) / split_name
    if not src_dir.is_dir() and b0_dir.is_dir():
        candidates = sorted(p for p in b0_dir.iterdir() if p.is_dir() and (p / split_name).is_dir())
        if len(candidates) == 1:
            src_dir = candidates[0] / split_name
    manifest = read_json(src_dir / "manifest.json")
    prov = manifest["provenance"]
    if prov.get("cap") != cap:
        raise ValueError(f"Mismatched b0 cap in {src_dir}: {prov.get('cap')} != {cap}")
    if prov.get("environment") != environment():
        raise ValueError(f"Mismatched b0 environment in {src_dir}")
    by_id = {r["id"]: r for r in read_rows(src_dir / "results.jsonl")}
    missing = [r["id"] for r in rows if r["id"] not in by_id]
    if missing:
        raise ValueError(f"Missing {len(missing)} case IDs in {src_dir}: {missing[:3]}")
    return [by_id[r["id"]] for r in rows]


def evaluate_cot(
    cfg,
    budget,
    *,
    gsm_limit=100,
    svamp_limit=100,
    ood_per_stratum=12,
    modes=None,
    seeds=None,
    active_loops=None,
    b0_from=None,
    report_name="report.json",
):
    require_gpu()
    locked = provenance(cfg)
    available_variants = set(variants_for(cfg))
    default_modes = ["b0", "identity_kvshare", "alrn_mlp", "alrn_kvshare", "knockout_alrn_kvshare"]
    active_modes = [m for m in (modes or default_modes) if m == "b0" or _mode_variant_and_ko(m)[0] in available_variants]
    eval_seeds = [int(s) for s in (seeds or [cfg["seeds"][0]])]
    tokenizer = tokenizer_for(cfg)
    cap = int(cfg["long_cap"])
    max_loops = int(cfg.get("max_extra_loops", 1))
    loops = max_loops if active_loops is None else int(active_loops)

    datasets = {
        "gsm_test": (split_rows(cfg, "gsm_test")[:gsm_limit], "prompt"),
        "svamp": (split_rows(cfg, "svamp")[:svamp_limit], "prompt"),
        "ood": (_stratified_ood(split_rows(cfg, "ood"), ood_per_stratum), "multi_prompt"),
    }

    auto_routed = active_loops is None and cfg.get("router_mode", "none") == "layer6_hard"
    root = cfg["work_dir"] / ("cot-eval" if active_loops is None else f"cot-eval-t{loops}")
    by_mode_split = defaultdict(dict)
    checkpoints_meta = {}
    metrics = {}
    routing_stats = {}

    for mode in active_modes:
        variant, ko_mode = _mode_variant_and_ko(mode)
        mode_seeds = eval_seeds[:1] if mode == "b0" else eval_seeds
        for seed in mode_seeds:
            if mode == "b0" and b0_from is not None:
                metrics[f"{mode}-{seed}"] = {}
                for split_name, (rows, _) in datasets.items():
                    scored = _load_b0_from(b0_from, seed, split_name, rows, cap)
                    metrics[f"{mode}-{seed}"][split_name] = free_metrics(scored)
                    for r in scored:
                        by_mode_split[mode, split_name][seed, r["id"]] = r
                        by_mode_split[mode, "all"][seed, f"{split_name}:{r['id']}"] = r
                continue
            if not budget.available():
                return
            model = load_model(cfg, variant).eval()
            ckpt_sha = None
            has_router = variant != "b0" and get_router(model, cfg) is not None
            if variant != "b0":
                sel = load_verified_selection(cfg, variant, seed, allow_source_drift=True)
                load_adapter(model, cfg, variant, sel["checkpoint"])
                set_knockout(model, cfg, ko_mode)
                set_active_loops(model, cfg, loops)
                if has_router:
                    set_use_router(model, cfg, auto_routed)
                ckpt_sha = sel["weights_sha256"]
                checkpoints_meta[f"{mode}-{seed}"] = {
                    "checkpoint": str(sel["checkpoint"]),
                    "weights_sha256": ckpt_sha,
                    "checkpoint_phase1_source_sha256": sel["checkpoint_phase1_source_sha256"],
                    "current_phase1_source_sha256": sel["current_phase1_source_sha256"],
                }
            metrics[f"{mode}-{seed}"] = {}
            sig_base = {
                "config_sha256": locked["config_sha256"],
                "manifest_sha256": locked["manifest_sha256"],
                "mode": mode,
                "seed": seed,
                "cap": cap,
                "environment": environment(),
                "checkpoint": ckpt_sha,
            }
            if active_loops is not None:
                sig_base["active_loops"] = loops
            elif has_router and auto_routed:
                sig_base["auto_routed"] = True
            for split_name, (rows, prompt_key) in datasets.items():
                out_dir = root / mode / str(seed) / split_name
                if has_router and auto_routed:
                    with record_router_decisions(model) as recorded:
                        scored = journal(
                            out_dir,
                            {**sig_base, "split": split_name, "count": len(rows)},
                            ([r] for r in rows),
                            lambda batch, pk=prompt_key, sn=split_name: [
                                _cot_row(
                                    r,
                                    rollout(model, tokenizer, dict(r, prompt=r[pk]), cap, deadline=budget.deadline)[0],
                                    sn,
                                )
                                for r in batch
                            ],
                            budget,
                        )
                        if recorded:
                            routing_stats[f"{mode}-{seed}-{split_name}"] = _summarize_routed(recorded, last_token_only=False)
                else:
                    scored = journal(
                        out_dir,
                        {**sig_base, "split": split_name, "count": len(rows)},
                        ([r] for r in rows),
                        lambda batch, pk=prompt_key, sn=split_name: [
                            _cot_row(
                                r,
                                rollout(model, tokenizer, dict(r, prompt=r[pk]), cap, deadline=budget.deadline)[0],
                                sn,
                            )
                            for r in batch
                        ],
                        budget,
                    )
                if scored is None:
                    return
                metrics[f"{mode}-{seed}"][split_name] = free_metrics(scored)
                for r in scored:
                    by_mode_split[mode, split_name][seed, r["id"]] = r
                    by_mode_split[mode, "all"][seed, f"{split_name}:{r['id']}"] = r
            del model
            torch.cuda.empty_cache()

    def aligned_pair(left_mode, right_mode, split_name):
        left = by_mode_split.get((left_mode, split_name), {})
        right = by_mode_split.get((right_mode, split_name), {})
        if not left or not right:
            return None
        # Broadcast single-seed b0 across eval_seeds if multiple seeds were evaluated.
        if right_mode == "b0" and len(eval_seeds) > 1:
            base_seed = eval_seeds[0]
            right = {(s, cid): right[base_seed, cid] for s, cid in left if (base_seed, cid) in right}
        return compare_cot(cfg, left, right)

    pairs = [
        ("alrn_kvshare", "b0"),
        ("alrn_kvshare", "b3"),
        ("alrn_kvshare", "identity_kvshare"),
        ("alrn_kvshare", "alrn_mlp"),
        ("alrn_kvshare", "knockout_alrn_kvshare"),
        ("alrn_mlp", "b0"),
        ("alrn_mlp", "identity_kvshare"),
        ("b3", "b0"),
        ("identity_kvshare", "b0"),
    ]
    comparisons = {}
    for split_name in (*datasets.keys(), "all"):
        split_cmp = {}
        for left_m, right_m in pairs:
            res = aligned_pair(left_m, right_m, split_name)
            if res is not None:
                split_cmp[f"{left_m}_vs_{right_m}"] = res
        comparisons[split_name] = split_cmp

    report_path = root / report_name
    out_report = {
        "provenance": locked,
        "active_loops": loops,
        "auto_routed": auto_routed,
        "b0_from": str(b0_from) if b0_from else None,
        "seeds": eval_seeds,
        "modes": active_modes,
        "sample_counts": {k: len(v[0]) for k, v in datasets.items()},
        "checkpoints": checkpoints_meta,
        "metrics": metrics,
        "comparisons": comparisons,
    }
    if routing_stats:
        out_report["routing_stats"] = routing_stats
    write_json(report_path, out_report)
    print(report_path, flush=True)
