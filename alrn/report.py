from collections import defaultdict
from itertools import combinations

import numpy as np

from .common import atomic_text, digest, file_hash, identity, read_json, read_rows, write_json
from .data import load_split

MODES = ("short", "self_terminate")
VARIANTS = ("b0", "b3", "alrn")
METRICS = ("accuracy", "mean_tokens", "p50_seconds", "p95_seconds")


def summarize(values):
    return np.array([
        values[:, 0].mean(),
        values[:, 1].mean(),
        *np.quantile(values[:, 2], [0.5, 0.95]),
    ])


def case_averages(groups, ids):
    return np.mean([
        [[run[case]["correct"], run[case]["output_tokens"], run[case]["seconds"]] for case in ids]
        for run in groups
    ], axis=0)


def comparison(values, strata, draws, seed):
    rng = np.random.default_rng(seed)
    variants = list(values)
    pairs = list(combinations(range(len(variants)), 2))
    distribution = np.empty((draws, len(pairs), len(METRICS)))
    for start in range(0, draws, 128):
        size = min(128, draws - start)
        indices = np.concatenate([
            rng.choice(indices, size=(size, len(indices)), replace=True) for indices in strata
        ], axis=1)
        summaries = []
        for variant in variants:
            picked = values[variant][indices]
            quantiles = np.quantile(picked[:, :, 2], [0.5, 0.95], axis=1).T
            summaries.append(np.column_stack((picked[:, :, :2].mean(axis=1), quantiles)))
        for pair, (base, variant) in enumerate(pairs):
            distribution[start:start + size, pair] = summaries[variant] - summaries[base]
    base_values = [summarize(values[variant]) for variant in variants]
    estimates = {variant: dict(zip(METRICS, estimate.tolist()))
                 for variant, estimate in zip(variants, base_values)}
    bounds = np.quantile(distribution, [0.025, 0.975], axis=0)
    contrasts = {
        f"{variants[variant]}-{variants[base]}": {
            metric: {"delta": float(base_values[variant][i] - base_values[base][i]),
                     "ci95": bounds[:, pair, i].tolist()}
            for i, metric in enumerate(METRICS)
        }
        for pair, (base, variant) in enumerate(pairs)
    }
    return {"count": len(next(iter(values.values()))), "metrics": estimates, "comparisons": contrasts}


def read_group(path, provenance, rows):
    manifest = read_json(path / "manifest.json")
    results = path / "results.jsonl"
    if manifest["provenance"] != provenance or manifest["sha256"] != file_hash(results):
        raise ValueError(f"Unmatched evaluation provenance at {path}")
    records = read_rows(results)
    if [record["id"] for record in records] != [row["id"] for row in rows]:
        raise ValueError(f"Missing, duplicate, or out-of-order results at {path}")
    return {record["id"]: record for record in records}


def decide(short, long, transfer=None):
    reasoning = short["comparisons"]["alrn-b3"]["accuracy"]
    effect = long["comparisons"]["alrn-b3"]
    reasoning_pass = reasoning["delta"] >= 0.03 - 1e-12 and reasoning["ci95"][0] > 0
    efficiency_pass = (
        effect["mean_tokens"]["delta"] < 0 and effect["p50_seconds"]["delta"] < 0
        and effect["accuracy"]["ci95"][0] >= -0.02 - 1e-12
    )
    n = transfer["comparisons"]["alrn-b3"]["accuracy"] if transfer is not None else None
    return {
        "reasoning_pass": reasoning_pass,
        "efficiency_pass": efficiency_pass,
        "accuracy_latency_tradeoff": effect["accuracy"]["delta"] > 0 and effect["p50_seconds"]["delta"] > 0,
        "independent_confirmation_needed": (
            not reasoning_pass
            and reasoning["ci95"][1] >= 0.03
        ),
        "round_two_candidate": reasoning_pass and n is not None and n["ci95"][0] <= 0,
        "whole_layer_followup": (
            not reasoning_pass and reasoning["ci95"][1] < 0.03
        ),
    }


def report(cfg, *, round_two=False, confirmation=False):
    work = cfg["work_dir"]
    root = work / ("confirmation" if confirmation else "round-two" if round_two else "round-one")
    lock = read_json(root / "checkpoints.json")
    calibration = read_json(work / "calibration" / "cap.json")
    runtime = lock["environment"]
    if (lock["config"] != identity(cfg) or calibration["provenance"]["config"] != identity(cfg)
            or calibration["provenance"]["environment"] != runtime):
        raise ValueError("Report settings differ from the locked evaluation")
    checkpoints = {(entry["variant"], entry["seed"]): entry["manifest"] for entry in lock["checkpoints"]}
    caps = {"short": calibration["short_cap"], "self_terminate": cfg["long_cap"]}
    report_data = {"config": identity(cfg), "environment": runtime, "calibration": calibration,
                   "checkpoints": lock["checkpoints"], "groups": {}}
    for mode in MODES:
        measurements = {variant: {} for variant in VARIANTS}
        all_rows = []
        bins = defaultdict(list)
        for split in lock["splits"]:
            rows = load_split(cfg, split)
            split_hash = digest(rows)
            all_rows.extend(rows)
            bins[split] = [row["id"] for row in rows]
            for row in rows:
                bins[f"{split}/{row['family']}/{row['depth']}"].append(row["id"])
            for variant in VARIANTS:
                for seed in ([None] if variant == "b0" else cfg["seeds"]):
                    tag = variant if seed is None else f"{variant}-{seed}"
                    manifest = checkpoints.get((variant, seed))
                    provenance = dict(config=identity(cfg), environment=runtime, variant=variant, seed=seed,
                                      mode=mode, split=split, cap=caps[mode], split_sha256=split_hash,
                                      weights_sha256=manifest["weights_sha256"] if manifest else None)
                    run = read_group(root / "eval" / tag / mode / split, provenance, rows)
                    measurements[variant].setdefault(seed, {}).update(run)
        bins = {"all": [row["id"] for row in all_rows], **bins}
        strata_by_id = {row["id"]: (row["family"], row["depth"]) for row in all_rows}
        groups = {}
        for name, ids in bins.items():
            by_stratum = defaultdict(list)
            for index, case in enumerate(ids):
                by_stratum[strata_by_id[case]].append(index)
            values = {variant: case_averages(runs.values(), ids) for variant, runs in measurements.items()}
            groups[name] = comparison(values, by_stratum.values(), cfg["bootstrap_draws"], cfg["data_seed"])
        report_data["groups"][mode] = groups
    short, long = (report_data["groups"][mode] for mode in MODES)
    primary = "confirmation" if confirmation else "transfer" if round_two else "test"
    if round_two:
        report_data["transfer_short_accuracy"] = short["transfer"]["comparisons"]["alrn-b3"]["accuracy"]
    else:
        transfer = short.get("transfer")
        if confirmation:
            original = read_json(work / "round-one" / "report.json")
            transfer = original["groups"]["short"]["transfer"]
        report_data["decision"] = decide(short[primary], long["all"], transfer)
    write_json(root / "report.json", report_data)
    atomic_text(root / "report.md", markdown(report_data))
    print(root / "report.md", flush=True)


def markdown(report):
    cap = report["calibration"]
    rates = ", ".join(f"{budget} = {rate:.1%}" for budget, rate in cap["completion_rates"].items())
    lines = ["# ALRN–LFM3 pilot", "",
             f"Short output cap **{cap['short_cap']}**. B0 validation completion by cap was {rates}.", "",
             "Metrics average seeds on each question before aggregation. Confidence intervals use paired bootstrap "
             "sampling within family and depth. Latency includes prefill and cached decode.", ""]
    if "decision" in report:
        labels = {
            "reasoning_pass": "Reasoning gate passed",
            "efficiency_pass": "Efficiency gate passed",
            "accuracy_latency_tradeoff": "Higher accuracy with higher median latency",
            "independent_confirmation_needed": "Independent confirmation needed",
            "round_two_candidate": "Eligible for the mixed-data follow-up",
            "whole_layer_followup": "Whole-layer recurrence is the next research comparison",
        }
        lines.extend(f"- {label} — {'yes' if report['decision'][key] else 'no'}" for key, label in labels.items())
    for mode, groups in report["groups"].items():
        title = "Short output" if mode == "short" else "Self-termination"
        lines += ["", f"## {title}", "",
                  "| Split / family / depth | Model | Questions | Accuracy | Mean tokens | p50 s | p95 s |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for name, group in groups.items():
            for variant, metrics in group["metrics"].items():
                lines.append(
                    f"| {name} | {variant.upper()} | {group['count']} | {metrics['accuracy']:.1%} | "
                    f"{metrics['mean_tokens']:.1f} | {metrics['p50_seconds']:.3f} | {metrics['p95_seconds']:.3f} |"
                )
        lines += ["", "| Split / family / depth | ALRN − B3 accuracy (95% CI), pp | Δ mean tokens | Δ p50 s |",
                  "|---|---:|---:|---:|"]
        for name, group in groups.items():
            effect = group["comparisons"]["alrn-b3"]
            accuracy = effect["accuracy"]
            low, high = accuracy["ci95"]
            lines.append(
                f"| {name} | {accuracy['delta']*100:+.2f} [{low*100:+.2f}, {high*100:+.2f}] | "
                f"{effect['mean_tokens']['delta']:+.1f} | {effect['p50_seconds']['delta']:+.3f} |"
            )
    return "\n".join(lines) + "\n"
