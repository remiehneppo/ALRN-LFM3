"""CPU statistical analysis, paired bootstrap CIs, historical diffing, and error audit extraction."""

import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
from statistics import median

import numpy as np

from ..common import read_json, read_rows, write_json, write_rows
from .v8_safety_eval import audit_visible_equations

DEFAULT_HIST_STATIC = Path("runs/v8b-3-confirm-a070/seed-123/transfer-v8-static-a070-400.jsonl")
DEFAULT_HIST_B0 = Path("runs/v8-confirm-3seed/transfer-b0-400.jsonl")


def summarize_branch(records: list[dict]) -> dict:
    """Compute main evaluation metrics for a single branch."""
    n = len(records)
    if n == 0:
        return {}
    correct = sum(bool(r["correct"]) for r in records)
    tot_tokens = sum(int(r["total_completion_tokens"]) for r in records)
    think_tokens = [int(r["thinking_tokens"]) for r in records]
    comp_tokens = [int(r["total_completion_tokens"]) for r in records]
    secs = sorted(float(r["seconds"]) for r in records)
    return {
        "n": n,
        "correct": correct,
        "accuracy": correct / n,
        "cap_hits": sum(r["stop_reason"] == "token_cap" for r in records),
        "invalid_thinking": sum(r["format_status"] == "invalid_thinking" for r in records),
        "invalid_answer": sum(r["format_status"] == "invalid_answer" for r in records),
        "total_completion_tokens": int(tot_tokens),
        "tokens_per_correct": float(tot_tokens / correct) if correct else None,
        "median_thinking_tokens": float(median(think_tokens)),
        "median_total_completion_tokens": float(median(comp_tokens)),
        "mean_seconds": float(np.mean(secs)),
        "p50_seconds": float(np.percentile(secs, 50)),
        "p95_seconds": float(np.percentile(secs, 95)),
    }


def paired_contingency(static_rows: list[dict], b0_rows: list[dict]) -> dict:
    """Compute the four paired outcome cells (both_correct, static_only, b0_only, both_wrong)."""
    s_map = {r["id"]: r for r in static_rows}
    b_map = {r["id"]: r for r in b0_rows}
    if s_map.keys() != b_map.keys():
        raise ValueError("Mismatched IDs between static and b0 records")
    both_correct = static_only = b0_only = both_wrong = 0
    for qid in s_map:
        sc = bool(s_map[qid]["correct"])
        bc = bool(b_map[qid]["correct"])
        if sc and bc:
            both_correct += 1
        elif sc and not bc:
            static_only += 1
        elif not sc and bc:
            b0_only += 1
        else:
            both_wrong += 1
    return {
        "n": len(s_map),
        "both_correct": both_correct,
        "static_only": static_only,
        "b0_only": b0_only,
        "both_wrong": both_wrong,
    }


def _bootstrap_metric_stats(
    s_cor: np.ndarray,
    b_cor: np.ndarray,
    s_tok: np.ndarray,
    b_tok: np.ndarray,
    s_sec: np.ndarray,
    b_sec: np.ndarray,
    idx: np.ndarray,
) -> dict:
    """Compute point estimates and 95% CIs across pre-sampled index matrix `idx` of shape (draws, n)."""
    draws = idx.shape[0]
    acc_deltas = np.empty(draws, dtype=np.float64)
    tpc_ratios = np.empty(draws, dtype=np.float64)
    tok_ratios = np.empty(draws, dtype=np.float64)
    p95_ratios = np.empty(draws, dtype=np.float64)

    chunk = 2000
    for start in range(0, draws, chunk):
        sl = idx[start:start + chunk]
        sc = s_cor[sl].sum(axis=1)
        bc = b_cor[sl].sum(axis=1)
        st = s_tok[sl].sum(axis=1)
        bt = b_tok[sl].sum(axis=1)
        n_obs = sl.shape[1]

        acc_deltas[start:start + chunk] = (sc - bc) / n_obs
        tok_ratios[start:start + chunk] = st / np.where(bt > 0, bt, np.nan)
        s_tpc = np.where(sc > 0, st / sc, np.nan)
        b_tpc = np.where(bc > 0, bt / bc, np.nan)
        tpc_ratios[start:start + chunk] = s_tpc / b_tpc

        s_p95 = np.percentile(s_sec[sl], 95, axis=1)
        b_p95 = np.percentile(b_sec[sl], 95, axis=1)
        p95_ratios[start:start + chunk] = s_p95 / np.where(b_p95 > 0, b_p95, np.nan)

    def _ci(arr: np.ndarray) -> list[float] | None:
        valid = arr[np.isfinite(arr)]
        if len(valid) == 0:
            return None
        return [float(x) for x in np.quantile(valid, [0.025, 0.975])]

    s_sum_c = float(s_cor.sum())
    b_sum_c = float(b_cor.sum())
    s_sum_t = float(s_tok.sum())
    b_sum_t = float(b_tok.sum())
    s_tpc_pt = (s_sum_t / s_sum_c) if s_sum_c else None
    b_tpc_pt = (b_sum_t / b_sum_c) if b_sum_c else None
    s_p95_pt = float(np.percentile(s_sec, 95))
    b_p95_pt = float(np.percentile(b_sec, 95))

    return {
        "accuracy_delta": {
            "static": float(s_cor.mean()),
            "b0": float(b_cor.mean()),
            "point": float(s_cor.mean() - b_cor.mean()),
            "ci95": _ci(acc_deltas),
        },
        "tokens_per_correct_ratio": {
            "static": s_tpc_pt,
            "b0": b_tpc_pt,
            "point": float(s_tpc_pt / b_tpc_pt) if (s_tpc_pt is not None and b_tpc_pt) else None,
            "ci95": _ci(tpc_ratios),
        },
        "total_tokens_ratio": {
            "static": int(s_sum_t),
            "b0": int(b_sum_t),
            "point": float(s_sum_t / b_sum_t) if b_sum_t else None,
            "ci95": _ci(tok_ratios),
        },
        "p95_seconds_ratio": {
            "static": s_p95_pt,
            "b0": b_p95_pt,
            "point": float(s_p95_pt / b_p95_pt) if b_p95_pt else None,
            "ci95": _ci(p95_ratios),
        },
    }


def paired_bootstrap(
    static_rows: list[dict],
    b0_rows: list[dict],
    *,
    mode: str,
    draws: int = 10000,
    seed: int = 42,
) -> dict:
    """Run 10,000-draw paired bootstrap matching each benchmark's sampling unit."""
    s_map = {r["id"]: r for r in static_rows}
    b_map = {r["id"]: r for r in b0_rows}
    if s_map.keys() != b_map.keys():
        raise ValueError("Mismatched IDs between static and b0 records")
    ids = [r["id"] for r in static_rows]
    s_list = [s_map[qid] for qid in ids]
    b_list = [b_map[qid] for qid in ids]

    s_cor = np.array([int(bool(r["correct"])) for r in s_list], dtype=np.float64)
    b_cor = np.array([int(bool(r["correct"])) for r in b_list], dtype=np.float64)
    s_tok = np.array([float(r["total_completion_tokens"]) for r in s_list], dtype=np.float64)
    b_tok = np.array([float(r["total_completion_tokens"]) for r in b_list], dtype=np.float64)
    s_sec = np.array([float(r["seconds"]) for r in s_list], dtype=np.float64)
    b_sec = np.array([float(r["seconds"]) for r in b_list], dtype=np.float64)

    rng = np.random.default_rng(seed)

    if mode in ("math400", "bbh_unseen", "mmlu_pro"):
        stratum_key = "family" if mode == "math400" else "task" if mode == "bbh_unseen" else "category"
        strata = defaultdict(list)
        for pos, r in enumerate(s_list):
            strata[r[stratum_key]].append(pos)
        parts = []
        for stratum in sorted(strata):
            positions = np.asarray(strata[stratum], dtype=np.int64)
            parts.append(positions[rng.integers(len(positions), size=(draws, len(positions)))])
        idx = np.concatenate(parts, axis=1)
        out = _bootstrap_metric_stats(s_cor, b_cor, s_tok, b_tok, s_sec, b_sec, idx)
        out["unit"] = f"stratified_by_{stratum_key}"
    elif mode == "gsm1k":
        idx = rng.integers(len(ids), size=(draws, len(ids)))
        out = _bootstrap_metric_stats(s_cor, b_cor, s_tok, b_tok, s_sec, b_sec, idx)
        out["unit"] = "question"
    elif mode == "gsm_symbolic":
        by_template = defaultdict(dict)
        for pos, r in enumerate(s_list):
            by_template[int(r["template_id"])][int(r["instance"])] = pos
        tids = sorted(by_template.keys())
        pair_pos = np.empty((len(tids), 2), dtype=np.int64)
        s_both = np.empty(len(tids), dtype=np.float64)
        b_both = np.empty(len(tids), dtype=np.float64)
        for t_idx, tid in enumerate(tids):
            if sorted(by_template[tid].keys()) != [0, 1]:
                raise ValueError(f"Incomplete template pair {tid} in gsm_symbolic records")
            p0, p1 = by_template[tid][0], by_template[tid][1]
            pair_pos[t_idx, 0] = p0
            pair_pos[t_idx, 1] = p1
            s_both[t_idx] = float(bool(s_list[p0]["correct"]) and bool(s_list[p1]["correct"]))
            b_both[t_idx] = float(bool(b_list[p0]["correct"]) and bool(b_list[p1]["correct"]))
        t_sample = rng.integers(len(tids), size=(draws, len(tids)))
        idx = pair_pos[t_sample].reshape(draws, 2 * len(tids))
        out = _bootstrap_metric_stats(s_cor, b_cor, s_tok, b_tok, s_sec, b_sec, idx)
        both_deltas = (s_both[t_sample] - b_both[t_sample]).mean(axis=1)
        out["both_instances_correct_delta"] = {
            "static": float(s_both.mean()),
            "b0": float(b_both.mean()),
            "point": float(s_both.mean() - b_both.mean()),
            "ci95": [float(x) for x in np.quantile(both_deltas, [0.025, 0.975])],
        }
        out["unit"] = "template_cluster"
        out["templates"] = len(tids)
    else:
        raise ValueError(f"Unknown bootstrap mode: {mode!r}")

    out["draws"] = draws
    out["seed"] = seed
    return out


def mechanism_breakdown(static_rows: list[dict], b0_rows: list[dict]) -> dict:
    """Break down static vs b0 outcomes by b0 token-cap hits vs finished completions."""
    s_map = {r["id"]: r for r in static_rows}
    b_map = {r["id"]: r for r in b0_rows}
    if s_map.keys() != b_map.keys():
        raise ValueError("Mismatched IDs between static and b0 records")

    b0_cap_total = b0_cap_rescued = b0_cap_both_wrong = b0_cap_static_cap = 0
    b0_fin_cor_total = b0_fin_cor_kept = b0_fin_cor_lost = 0
    b0_fin_wrong_total = b0_fin_wrong_rescued = 0
    both_fin_diff = both_fin_diff_static_right = both_fin_diff_b0_right = both_fin_diff_both_wrong = 0

    for qid in s_map:
        s = s_map[qid]
        b = b_map[qid]
        b_cap = b["stop_reason"] == "token_cap"
        s_cap = s["stop_reason"] == "token_cap"
        sc = bool(s["correct"])
        bc = bool(b["correct"])

        if b_cap:
            b0_cap_total += 1
            if sc:
                b0_cap_rescued += 1
            else:
                b0_cap_both_wrong += 1
                if s_cap:
                    b0_cap_static_cap += 1
        elif bc:
            b0_fin_cor_total += 1
            if sc:
                b0_fin_cor_kept += 1
            else:
                b0_fin_cor_lost += 1
        else:
            b0_fin_wrong_total += 1
            if sc:
                b0_fin_wrong_rescued += 1

        if not b_cap and not s_cap and s["answer"] != b["answer"]:
            both_fin_diff += 1
            if sc and not bc:
                both_fin_diff_static_right += 1
            elif bc and not sc:
                both_fin_diff_b0_right += 1
            else:
                both_fin_diff_both_wrong += 1

    return {
        "b0_cap_total": b0_cap_total,
        "b0_cap_rescued_by_static": b0_cap_rescued,
        "b0_cap_both_wrong": b0_cap_both_wrong,
        "b0_cap_both_cap": b0_cap_static_cap,
        "b0_finished_correct_total": b0_fin_cor_total,
        "b0_finished_correct_kept_by_static": b0_fin_cor_kept,
        "b0_finished_correct_lost_by_static": b0_fin_cor_lost,
        "b0_finished_wrong_total": b0_fin_wrong_total,
        "b0_finished_wrong_rescued_by_static": b0_fin_wrong_rescued,
        "both_finished_diff_answer": both_fin_diff,
        "both_finished_diff_static_right": both_fin_diff_static_right,
        "both_finished_diff_b0_right": both_fin_diff_b0_right,
        "both_finished_diff_both_wrong": both_fin_diff_both_wrong,
    }


def compare_with_history(current_rows: list[dict], history_rows: list[dict]) -> dict:
    """Compare current rollouts ID-by-ID against historical Math 400 rollout records."""
    cur = {r["id"]: r for r in current_rows}
    hist = {r["id"]: r for r in history_rows}
    if cur.keys() != hist.keys():
        raise ValueError("Current and historical ID sets do not match")

    fields = ("correct", "answer", "total_completion_tokens", "thinking_tokens", "stop_reason", "format_status")
    diffs = []
    field_mismatch_counts = Counter()
    for qid in sorted(cur):
        c = cur[qid]
        h = hist[qid]
        changed = {}
        for f in fields:
            if c.get(f) != h.get(f):
                changed[f] = {"current": c.get(f), "history": h.get(f)}
                field_mismatch_counts[f] += 1
        if changed:
            diffs.append({"id": qid, "family": c["family"], "changes": changed})

    cur_correct_ids = {qid for qid, r in cur.items() if r["correct"]}
    hist_correct_ids = {qid for qid, r in hist.items() if r["correct"]}
    return {
        "n": len(cur),
        "current_correct": len(cur_correct_ids),
        "history_correct": len(hist_correct_ids),
        "correct_set_identical": cur_correct_ids == hist_correct_ids,
        "only_current_correct": sorted(cur_correct_ids - hist_correct_ids),
        "only_history_correct": sorted(hist_correct_ids - cur_correct_ids),
        "exact_all_fields_match_count": len(cur) - len(diffs),
        "any_field_diff_count": len(diffs),
        "field_mismatch_counts": dict(field_mismatch_counts),
        "diffs": diffs,
    }


def symbolic_template_summary(static_rows: list[dict], b0_rows: list[dict]) -> dict:
    """Summarize template-level consistency (both/one/neither) on GSM-Symbolic."""
    s_map = {r["id"]: r for r in static_rows}
    b_map = {r["id"]: r for r in b0_rows}
    by_tid = defaultdict(dict)
    for qid, r in s_map.items():
        by_tid[int(r["template_id"])][int(r["instance"])] = (r, b_map[qid])

    def _subset_stats(tids: list[int]) -> dict:
        counts = {"b0": Counter(), "static": Counter(), "transitions": Counter()}
        s_inst_correct = b_inst_correct = 0
        for tid in tids:
            s0, b0 = by_tid[tid][0]
            s1, b1 = by_tid[tid][1]
            s_ok = int(bool(s0["correct"])) + int(bool(s1["correct"]))
            b_ok = int(bool(b0["correct"])) + int(bool(b1["correct"]))
            s_inst_correct += s_ok
            b_inst_correct += b_ok
            s_cat = "both_correct" if s_ok == 2 else "one_correct" if s_ok == 1 else "both_wrong"
            b_cat = "both_correct" if b_ok == 2 else "one_correct" if b_ok == 1 else "both_wrong"
            counts["static"][s_cat] += 1
            counts["b0"][b_cat] += 1
            counts["transitions"][f"{b_cat}->{s_cat}"] += 1
        n_t = len(tids)
        return {
            "templates": n_t,
            "instances": 2 * n_t,
            "static_instance_correct": s_inst_correct,
            "b0_instance_correct": b_inst_correct,
            "static": {k: counts["static"][k] for k in ("both_correct", "one_correct", "both_wrong")},
            "b0": {k: counts["b0"][k] for k in ("both_correct", "one_correct", "both_wrong")},
            "transitions": dict(sorted(counts["transitions"].items())),
        }

    all_tids = sorted(by_tid.keys())
    in_m400 = [tid for tid in all_tids if bool(by_tid[tid][0][0].get("original_in_math400"))]
    not_in_m400 = [tid for tid in all_tids if not bool(by_tid[tid][0][0].get("original_in_math400"))]
    return {
        "overall": _subset_stats(all_tids),
        "original_in_math400_true": _subset_stats(in_m400),
        "original_in_math400_false": _subset_stats(not_in_m400),
    }


def _classify_failure(rec: dict, completion_text: str | None) -> tuple[str, dict]:
    if rec["stop_reason"] == "token_cap":
        return "token_cap", {}
    if rec["format_status"] == "invalid_thinking":
        return "invalid_thinking", {}
    if rec["stop_reason"] == "missing_eos":
        return "missing_eos", {}
    if rec["format_status"] == "invalid_answer":
        return "extraction_or_format_error", {}
    audit = {}
    if completion_text:
        cleaned = completion_text.replace("<think>", "").replace("</think>", "")
        eq = audit_visible_equations(cleaned)
        if eq["equations_wrong"] > 0:
            audit = {
                "equations_found": eq["equations_found"],
                "equations_wrong": eq["equations_wrong"],
                "wrong_equations": [d for d in eq["details"] if not d["valid"]],
            }
    return "wrong_numeric_answer", audit


def extract_cases_for_audit(
    *,
    questions: list[dict],
    static_rows: list[dict],
    b0_rows: list[dict],
    static_completions: dict[str, str],
    b0_completions: dict[str, str],
    max_wins: int | None = None,
    max_losses: int | None = None,
) -> list[dict]:
    """Extract win (static_only) and loss (b0_only) cases deterministically ordered by sha256(id)."""
    q_map = {r["id"]: r for r in questions}
    s_map = {r["id"]: r for r in static_rows}
    b_map = {r["id"]: r for r in b0_rows}

    wins, losses = [], []
    for qid in s_map:
        sc = bool(s_map[qid]["correct"])
        bc = bool(b_map[qid]["correct"])
        if sc and not bc:
            wins.append(qid)
        elif bc and not sc:
            losses.append(qid)

    wins.sort(key=lambda i: hashlib.sha256(i.encode()).hexdigest())
    losses.sort(key=lambda i: hashlib.sha256(i.encode()).hexdigest())
    if max_wins is not None:
        wins = wins[:max_wins]
    if max_losses is not None:
        losses = losses[:max_losses]

    cases = []
    for kind, id_list in (("static_win", wins), ("static_loss", losses)):
        for qid in id_list:
            s_rec = s_map[qid]
            b_rec = b_map[qid]
            s_comp = static_completions.get(qid, "")
            b_comp = b0_completions.get(qid, "")
            failing_rec = b_rec if kind == "static_win" else s_rec
            failing_comp = b_comp if kind == "static_win" else s_comp
            cause, eq_evidence = _classify_failure(failing_rec, failing_comp)
            cases.append({
                "case_type": kind,
                "id": qid,
                "id_sha256": hashlib.sha256(qid.encode()).hexdigest(),
                "family": s_rec["family"],
                "prompt": q_map[qid]["prompt"],
                "expected": s_rec["expected"],
                "observable_cause": cause,
                "equation_evidence": eq_evidence,
                "static": {
                    "correct": s_rec["correct"],
                    "answer": s_rec["answer"],
                    "stop_reason": s_rec["stop_reason"],
                    "format_status": s_rec["format_status"],
                    "thinking_tokens": s_rec["thinking_tokens"],
                    "total_completion_tokens": s_rec["total_completion_tokens"],
                    "completion": s_comp,
                },
                "b0": {
                    "correct": b_rec["correct"],
                    "answer": b_rec["answer"],
                    "stop_reason": b_rec["stop_reason"],
                    "format_status": b_rec["format_status"],
                    "thinking_tokens": b_rec["thinking_tokens"],
                    "total_completion_tokens": b_rec["total_completion_tokens"],
                    "completion": b_comp,
                },
            })
    return cases


def analyze_run(
    run_dir: Path,
    *,
    mode: str,
    dataset_manifest: Path | None = None,
    hist_static: Path | None = None,
    hist_b0: Path | None = None,
    draws: int = 10000,
    seed: int = 42,
) -> tuple[dict, list[dict]]:
    """Run complete post-evaluation statistical and mechanism analysis on a finished pilot run."""
    report = read_json(run_dir / "report.json")
    questions = read_rows(run_dir / "questions.jsonl")
    static_rows = read_rows(run_dir / "transfer-static.jsonl")
    b0_rows = read_rows(run_dir / "transfer-b0.jsonl")
    s_comp = {r["id"]: r["completion"] for r in read_rows(run_dir / "completions-static.jsonl")} if (run_dir / "completions-static.jsonl").exists() else {}
    b_comp = {r["id"]: r["completion"] for r in read_rows(run_dir / "completions-b0.jsonl")} if (run_dir / "completions-b0.jsonl").exists() else {}

    summary = {
        "mode": mode,
        "run_dir": str(run_dir),
        "run_fingerprint": report.get("run_fingerprint"),
        "questions_sha256": report.get("questions_sha256"),
        "b0": summarize_branch(b0_rows),
        "static": summarize_branch(static_rows),
        "paired_cells": paired_contingency(static_rows, b0_rows),
        "bootstrap": paired_bootstrap(static_rows, b0_rows, mode=mode, draws=draws, seed=seed),
        "mechanism": mechanism_breakdown(static_rows, b0_rows),
    }

    if mode in ("math400", "bbh_unseen", "mmlu_pro"):
        stratum_key = "family" if mode == "math400" else "task" if mode == "bbh_unseen" else "category"
        by_stratum = {}
        for key in sorted({r[stratum_key] for r in static_rows}):
            sf = [r for r in static_rows if r[stratum_key] == key]
            bf = [r for r in b0_rows if r[stratum_key] == key]
            by_stratum[key] = {
                "b0": summarize_branch(bf),
                "static": summarize_branch(sf),
                "paired_cells": paired_contingency(sf, bf),
                "mechanism": mechanism_breakdown(sf, bf),
            }
        summary[f"by_{stratum_key}"] = by_stratum
        if mode == "math400":
            if hist_static and hist_static.exists():
                summary["history_diff_static"] = compare_with_history(static_rows, read_rows(hist_static))
            if hist_b0 and hist_b0.exists():
                summary["history_diff_b0"] = compare_with_history(b0_rows, read_rows(hist_b0))

    if mode == "gsm1k" and dataset_manifest is not None:
        dm = read_json(dataset_manifest)
        near_ids = {m["id"] for m in dm.get("near_duplicates", [])}
        if near_ids:
            sf_clean = [r for r in static_rows if r["id"] not in near_ids]
            bf_clean = [r for r in b0_rows if r["id"] not in near_ids]
            summary["near_duplicate_sensitivity"] = {
                "excluded_ids": sorted(near_ids),
                "excluded_count": len(near_ids),
                "b0": summarize_branch(bf_clean),
                "static": summarize_branch(sf_clean),
                "paired_cells": paired_contingency(sf_clean, bf_clean),
                "bootstrap": paired_bootstrap(sf_clean, bf_clean, mode="gsm1k", draws=draws, seed=seed),
            }
        else:
            summary["near_duplicate_sensitivity"] = {"excluded_count": 0}

    if mode == "gsm_symbolic":
        summary["template_consistency"] = symbolic_template_summary(static_rows, b0_rows)

    max_w = 30 if mode == "gsm1k" else None
    max_l = 30 if mode == "gsm1k" else None
    audit_cases = extract_cases_for_audit(
        questions=questions,
        static_rows=static_rows,
        b0_rows=b0_rows,
        static_completions=s_comp,
        b0_completions=b_comp,
        max_wins=max_w,
        max_losses=max_l,
    )
    summary["audit_case_counts"] = dict(Counter(c["case_type"] for c in audit_cases))
    summary["audit_cause_counts"] = {
        ctype: dict(Counter(c["observable_cause"] for c in audit_cases if c["case_type"] == ctype))
        for ctype in ("static_win", "static_loss")
    }
    return summary, audit_cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("math400", "gsm1k", "gsm_symbolic", "bbh_unseen", "mmlu_pro"), required=True)
    parser.add_argument("--dataset-manifest", type=Path, default=None)
    parser.add_argument("--hist-static", type=Path, default=DEFAULT_HIST_STATIC)
    parser.add_argument("--hist-b0", type=Path, default=DEFAULT_HIST_B0)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary, cases = analyze_run(
        args.run_dir,
        mode=args.mode,
        dataset_manifest=args.dataset_manifest,
        hist_static=args.hist_static if args.mode == "math400" else None,
        hist_b0=args.hist_b0 if args.mode == "math400" else None,
        draws=args.draws,
        seed=args.seed,
    )
    write_json(args.run_dir / "analysis.json", summary)
    write_rows(args.run_dir / "audit-cases.jsonl", cases)
    b = summary["b0"]
    s = summary["static"]
    ci = summary["bootstrap"]["accuracy_delta"]
    tpc_ci = summary["bootstrap"]["tokens_per_correct_ratio"]
    print(
        f"[analysis {args.mode}] n={s['n']} | b0={b['correct']}/{b['n']} ({b['accuracy']*100:.2f}%, "
        f"tpc={b['tokens_per_correct']:.1f}) | static={s['correct']}/{s['n']} ({s['accuracy']*100:.2f}%, "
        f"tpc={s['tokens_per_correct']:.1f}) | delta={ci['point']*100:+.2f}% "
        f"CI95=[{ci['ci95'][0]*100:+.2f}%, {ci['ci95'][1]*100:+.2f}%] | "
        f"tpc_ratio={tpc_ci['point']:.3f} [{tpc_ci['ci95'][0]:.3f}, {tpc_ci['ci95'][1]:.3f}]",
        flush=True,
    )


if __name__ == "__main__":
    main()
