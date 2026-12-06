from collections import defaultdict
import gc

import torch

from ..common import file_hash, read_rows, write_json
from ..data import tokenizer_for
from ..model import environment, load_adapter, load_model, require_gpu, set_active_loops
from .data import split_rows
from .phase1 import accuracy, journal, knockout, score_cases, selections, variants_for
from .runtime import provenance
from .scoring import paired

FIELDS = ("state", "answer", "multi")


def _summarize_records(records_by_key, seeds):
    """Aggregate accuracy across all seeds, per seed, and per (family, depth) stratum."""
    all_rows = list(records_by_key.values())
    overall = accuracy(all_rows)["all"]
    per_seed = {}
    for seed in seeds:
        seed_rows = [row for (row_seed, _), row in records_by_key.items() if row_seed == seed]
        per_seed[str(seed)] = {field: accuracy(seed_rows)["all"][field] for field in FIELDS}
    strata_rows = defaultdict(list)
    for row in all_rows:
        strata_rows[f"{row['family']}:{row['depth']}"].append(row)
    by_stratum = {}
    for key in sorted(strata_rows):
        group = strata_rows[key]
        by_stratum[key] = {
            "count": len(group) // len(seeds),
            **{field: sum(row[field] for row in group) / len(group) for field in FIELDS},
        }
    return {
        **{field: overall[field] for field in FIELDS},
        "cases_per_seed": len(all_rows) // len(seeds),
        "per_seed": per_seed,
        "by_stratum": by_stratum,
    }


def _filter_family(records_by_key, family):
    return {key: row for key, row in records_by_key.items() if row["family"] == family}


def _compute_comparisons(ood_records, b3_ood, loops, draws, data_seed):
    """Compute paired stratified bootstrap comparisons on OOD (all and pointer-only)."""
    out = {}
    scopes = (
        ("ood", ood_records, b3_ood),
        (
            "ood_pointer",
            {
                variant: {t: _filter_family(rows, "pointer") for t, rows in by_loop.items()}
                for variant, by_loop in ood_records.items()
            },
            _filter_family(b3_ood, "pointer"),
        ),
    )
    for scope_name, scoped_records, scoped_b3 in scopes:
        scope_cmp = {}
        kv = scoped_records.get("alrn_kvshare", {})
        ident = scoped_records.get("identity_kvshare", {})
        if kv:
            scope_cmp["multi_kvshare_minus_b3"] = {
                str(t): paired(kv[t], scoped_b3, "multi", draws, data_seed) for t in loops
            }
            scope_cmp["state_kvshare_minus_b3"] = {
                str(t): paired(kv[t], scoped_b3, "state", draws, data_seed) for t in loops
            }
            if 1 in kv:
                scope_cmp["multi_kvshare_minus_t1"] = {
                    str(t): paired(kv[t], kv[1], "multi", draws, data_seed) for t in loops
                }
        if kv and ident:
            scope_cmp["multi_kvshare_minus_identity"] = {
                str(t): paired(kv[t], ident[t], "multi", draws, data_seed) for t in loops
            }
            scope_cmp["state_kvshare_minus_identity"] = {
                str(t): paired(kv[t], ident[t], "state", draws, data_seed) for t in loops
            }
        if ident and 1 in ident:
            scope_cmp["multi_identity_minus_t1"] = {
                str(t): paired(ident[t], ident[1], "multi", draws, data_seed) for t in loops
            }
        out[scope_name] = scope_cmp
    return out


def _compute_peak_loops(summary, variants, loops):
    """Identify the loop count T maximizing multi accuracy per split, variant, and stratum."""
    peaks = {}
    for split, split_summary in summary.items():
        peaks[split] = {}
        for variant in variants:
            if variant not in split_summary:
                continue
            by_t = split_summary[variant]
            strata = sorted(by_t[str(loops[0])]["by_stratum"])
            variant_peaks = {}
            best_all_t = max(loops, key=lambda t: (by_t[str(t)]["multi"], -t))
            variant_peaks["all"] = {"T": best_all_t, "multi": by_t[str(best_all_t)]["multi"]}
            for stratum in strata:
                best_t = max(loops, key=lambda t: (by_t[str(t)]["by_stratum"][stratum]["multi"], -t))
                variant_peaks[stratum] = {
                    "T": best_t,
                    "multi": by_t[str(best_t)]["by_stratum"][stratum]["multi"],
                }
            peaks[split][variant] = variant_peaks
    return peaks


def evaluate_loop_scaling(
    cfg,
    budget,
    *,
    loops=(0, 1, 2, 3, 4, 5, 6),
    variants=("alrn_kvshare", "identity_kvshare"),
    splits=("ood", "test"),
    stage="solver",
):
    """Sweep test-time recurrence loop counts across locked Phase 1 checkpoints."""
    require_gpu()
    loops = [int(t) for t in loops]
    variants = list(variants)
    splits = list(splits)
    available_variants = set(variants_for(cfg))
    unknown = [v for v in variants if v not in available_variants]
    if unknown:
        raise ValueError(f"Variants not configured in {cfg.get('variants')}: {unknown}")

    locked = provenance(cfg)
    picked = selections(cfg, stage)
    if not picked:
        raise FileNotFoundError(f"Missing verified Phase 1 selections for stage={stage!r}")

    tokenizer = tokenizer_for(cfg)
    held = {split: split_rows(cfg, split) for split in splits}
    seeds = list(cfg["seeds"])

    b3_records = {split: {} for split in splits}
    for split in splits:
        expected_count = len(held[split])
        for seed in seeds:
            b3_path = cfg["work_dir"] / f"{stage}-eval" / "b3" / str(seed) / split / "results.jsonl"
            if not b3_path.is_file():
                raise FileNotFoundError(f"Missing b3 baseline results: {b3_path}")
            rows = read_rows(b3_path)
            if len(rows) != expected_count:
                raise ValueError(f"Expected {expected_count} rows in {b3_path}, got {len(rows)}")
            b3_records[split].update({(seed, row["id"]): row for row in rows})

    records = {split: {variant: {t: {} for t in loops} for variant in variants} for split in splits}
    for variant in variants:
        for seed in seeds:
            if not budget.available():
                return None
            checkpoint = picked[(variant, seed)]
            model = load_model(cfg, variant).eval()
            load_adapter(model, cfg, variant, checkpoint)
            knockout(model, cfg, "full")
            signature = dict(
                locked,
                variant=variant,
                seed=seed,
                environment=environment(),
                checkpoint=file_hash(checkpoint / "adapter.safetensors"),
            )
            for t in loops:
                set_active_loops(model, cfg, t)
                for split in splits:
                    source = held[split]
                    eval_dir = cfg["work_dir"] / "loop-scaling" / variant / str(seed) / f"{split}-t{t}"
                    rows = journal(
                        eval_dir,
                        {**signature, "split": split, "active_loops": t},
                        (source[i:i + 16] for i in range(0, len(source), 16)),
                        lambda batch: score_cases(model, tokenizer, batch),
                        budget,
                    )
                    if rows is None:
                        return None
                    records[split][variant][t].update({(seed, row["id"]): row for row in rows})
            del model
            gc.collect()
            torch.cuda.empty_cache()

    summary = {}
    for split in splits:
        split_summary = {"b3": {"baseline": _summarize_records(b3_records[split], seeds)}}
        for variant in variants:
            split_summary[variant] = {
                str(t): _summarize_records(records[split][variant][t], seeds)
                for t in loops
            }
        summary[split] = split_summary

    comparisons = {}
    if "ood" in records:
        comparisons = _compute_comparisons(
            records["ood"], b3_records["ood"], loops, cfg["bootstrap_draws"], cfg["data_seed"]
        )

    peak_loops = _compute_peak_loops(summary, variants, loops)
    report = {
        "provenance": locked,
        "environment": environment(),
        "loops": loops,
        "variants": variants,
        "seeds": seeds,
        "splits": splits,
        "checkpoints": {f"{v}-{s}": str(picked[(v, s)]) for v in variants for s in seeds},
        "checkpoint_sha256": {
            f"{v}-{s}": file_hash(picked[(v, s)] / "adapter.safetensors")
            for v in variants for s in seeds
        },
        "summary": summary,
        "comparisons": comparisons,
        "peak_loops": peak_loops,
    }
    report_path = cfg["work_dir"] / "loop-scaling" / "report.json"
    write_json(report_path, report)

    for split in splits:
        print(f"=== Loop Scaling ({split}) ===", flush=True)
        b3_multi = summary[split]["b3"]["baseline"]["multi"]
        print(f"b3 baseline multi={b3_multi:.4f}", flush=True)
        for variant in variants:
            line = " ".join(
                f"T={t}:multi={summary[split][variant][str(t)]['multi']:.4f}"
                for t in loops
            )
            print(f"{variant}: {line}", flush=True)

    return report
