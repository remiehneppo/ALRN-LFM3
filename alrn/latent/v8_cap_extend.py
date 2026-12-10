"""Extend greedy cap-hit rollouts from a completed cap=1024 run to a higher exact cap (e.g., 2048)."""

import argparse
import hashlib
from pathlib import Path
from statistics import median

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..__main__ import exclusive
from ..common import digest, file_hash, read_json, read_rows, write_json, write_rows
from .scoring import render_problem, rollout
from .v8_infer import DEFAULT_CHECKPOINT, MODEL_ID, REVISION, load_for_inference
from .v8_pilot import (
    WARMUP_ROW,
    PilotJournal,
    aggregate_metrics,
    collect_provenance,
)
from .v8_scratchpad import bypass_v8, clear_v8_cache, detach_v8
from .v8_transfer import paired_stats

EOS_MATCH_FIELDS = (
    "answer",
    "correct",
    "thinking_tokens",
    "total_completion_tokens",
    "stop_reason",
    "format_status",
)


def load_base_run(base_dir: Path):
    """Load and validate all artifacts of a completed base pilot run."""
    report = read_json(base_dir / "report.json")
    questions = read_rows(base_dir / "questions.jsonl")
    q_ids = [r["id"] for r in questions]
    records = {}
    completions = {}
    for branch in ("b0", "static"):
        rec_rows = read_rows(base_dir / f"transfer-{branch}.jsonl")
        comp_rows = read_rows(base_dir / f"completions-{branch}.jsonl")
        if [r["id"] for r in rec_rows] != q_ids or [r["id"] for r in comp_rows] != q_ids:
            raise ValueError(f"Base run {base_dir} has misaligned IDs for branch {branch}")
        records[branch] = {r["id"]: r for r in rec_rows}
        completions[branch] = {r["id"]: r["completion"] for r in comp_rows}
    return report, questions, records, completions


def select_eos_verify_ids(questions: list[dict], base_records: dict[str, dict[str, dict]], count: int) -> list[str]:
    """Deterministically select `count` IDs that reached EOS in both branches at base cap."""
    if count <= 0:
        return []
    eligible = [
        r["id"] for r in questions
        if base_records["b0"][r["id"]]["stop_reason"] == "eos"
        and base_records["static"][r["id"]]["stop_reason"] == "eos"
    ]
    eligible.sort(key=lambda qid: hashlib.sha256(qid.encode()).hexdigest())
    if len(eligible) < count:
        raise ValueError(f"Requested {count} EOS verification IDs, but only {len(eligible)} eligible")
    return eligible[:count]


def verify_eos_determinism(
    verify_ids: list[str],
    q_map: dict[str, dict],
    base_records: dict[str, dict[str, dict]],
    run_one,
    *,
    branches: tuple[str, ...] = ("b0", "static"),
) -> dict:
    """Re-run selected EOS questions at target_cap and assert bit-exact prefix determinism."""
    if not verify_ids:
        return {"verified_ids": [], "checks": 0, "exact_matches": 0, "passed": True}
    mismatches = []
    checks = 0
    for qid in verify_ids:
        row = q_map[qid]
        for branch in branches:
            rec, _ = run_one(branch, row)
            checks += 1
            base = base_records[branch][qid]
            diffs = {
                f: {"base": base.get(f), "extended": rec.get(f)}
                for f in EOS_MATCH_FIELDS
                if base.get(f) != rec.get(f)
            }
            if diffs:
                mismatches.append({"branch": branch, "id": qid, "diffs": diffs})
    if mismatches:
        raise ValueError(f"EOS prefix-determinism check failed: {mismatches[:3]}")
    return {
        "verified_ids": verify_ids,
        "checks": checks,
        "exact_matches": checks,
        "passed": True,
    }


def _interleaved_cap_schedule(cap_targets: dict[str, list[dict]], block_size: int = 50):
    """Yield `(branch, row)` pairs alternating blocks of `block_size` across branches."""
    branches = tuple(cap_targets.keys())
    max_len = max((len(v) for v in cap_targets.values()), default=0)
    for block_idx, start in enumerate(range(0, max_len, block_size)):
        order = branches if block_idx % 2 == 0 else tuple(reversed(branches))
        for branch in order:
            for row in cap_targets[branch][start:start + block_size]:
                yield branch, row


def extend_cap_hits(
    *,
    base_dir: Path,
    base_report: dict,
    questions: list[dict],
    base_records: dict[str, dict[str, dict]],
    base_completions: dict[str, dict[str, str]],
    provenance: dict,
    run_fp: str,
    run_one,
    warmup_fn,
    out_dir: Path,
    verify_eos: int = 10,
    block_size: int = 50,
    stop_after: int | None = None,
):
    """Run EOS verification + exact target-cap rollouts for base cap-hit cases, then merge."""
    q_map = {r["id"]: r for r in questions}
    cap_targets = {
        branch: [r for r in questions if base_records[branch][r["id"]]["stop_reason"] == "token_cap"]
        for branch in ("b0", "static")
    }
    cap_target_ids = {b: {r["id"] for r in items} for b, items in cap_targets.items()}
    total_needed = sum(len(v) for v in cap_targets.values())

    journal = PilotJournal(out_dir / "progress.sqlite", run_fp, provenance)
    try:
        done = {b: journal.load_done(b) for b in ("b0", "static")}
        done_comps = {b: journal.load_completions(b) for b in ("b0", "static")}
        pending = total_needed - sum(len(done[b]) for b in ("b0", "static"))

        if warmup_fn is not None and (pending > 0 or not (out_dir / "eos_check.json").exists()):
            for b in ("b0", "static"):
                warmup_fn(b)

        eos_check_path = out_dir / "eos_check.json"
        if eos_check_path.exists():
            eos_check = read_json(eos_check_path)
            if eos_check.get("run_fingerprint") != run_fp or not eos_check.get("passed"):
                raise ValueError(f"Existing {eos_check_path} does not match current run_fingerprint")
        else:
            verify_ids = select_eos_verify_ids(questions, base_records, verify_eos)
            eos_check = verify_eos_determinism(verify_ids, q_map, base_records, run_one)
            eos_check["run_fingerprint"] = run_fp
            write_json(eos_check_path, eos_check)
            print(
                f"[v8_cap_extend] EOS prefix-determinism passed: "
                f"{eos_check['exact_matches']}/{eos_check['checks']} exact matches",
                flush=True,
            )

        already_done = sum(len(done[b]) for b in ("b0", "static"))
        new_count = 0
        new_elapsed = 0.0
        for branch, row in _interleaved_cap_schedule(cap_targets, block_size=block_size):
            qid = row["id"]
            if qid in done[branch]:
                continue
            rec, comp_text = run_one(branch, row)
            rec = {
                **rec,
                "run_fingerprint": run_fp,
                "branch": branch,
                "extended_from_cap1024": True,
            }
            for extra in ("template_id", "instance", "original_id", "original_in_math400", "task", "category"):
                if extra in row and extra not in rec:
                    rec[extra] = row[extra]
            journal.record(branch, rec, comp_text)
            done[branch][qid] = rec
            done_comps[branch][qid] = comp_text
            new_count += 1
            new_elapsed += float(rec["seconds"])

            total_completed = already_done + new_count
            if total_completed % 25 == 0 or total_completed == total_needed:
                n_b = len(done[branch])
                tot_b = len(cap_targets[branch])
                recs_b = list(done[branch].values())
                acc_b = sum(r["correct"] for r in recs_b) / len(recs_b)
                med_b = median(r["thinking_tokens"] for r in recs_b)
                caps_b = sum(r["stop_reason"] == "token_cap" for r in recs_b)
                invs_b = sum(r["format_status"] == "invalid_thinking" for r in recs_b)
                print(
                    f"  [extend {branch:7s} {n_b:3d}/{tot_b}] total={total_completed}/{total_needed} "
                    f"acc={acc_b*100:5.1f}% med_think={med_b:6.1f} cap={caps_b} inv={invs_b}",
                    flush=True,
                )
            if total_completed % 50 == 0 and new_count > 0:
                rem = total_needed - total_completed
                eta_min = (new_elapsed / new_count) * rem / 60.0
                print(
                    f"  [ETA] done={total_completed}/{total_needed} "
                    f"mean_sec={new_elapsed / new_count:.2f}s remaining={rem} eta={eta_min:.1f}m",
                    flush=True,
                )
            if stop_after is not None and new_count >= stop_after:
                write_json(
                    out_dir / "progress.json",
                    {
                        "run_fingerprint": run_fp,
                        "base_run": str(base_dir),
                        "completed_extensions": {b: len(done[b]) for b in ("b0", "static")},
                        "needed_extensions": {b: len(cap_targets[b]) for b in ("b0", "static")},
                    },
                )
                return None, False

        complete = all(cap_target_ids[b].issubset(done[b].keys()) for b in ("b0", "static"))
        if not complete:
            return None, False

        merged_records = {}
        merged_completions = {}
        for branch in ("b0", "static"):
            branch_recs = []
            branch_comps = []
            for row in questions:
                qid = row["id"]
                if qid in cap_target_ids[branch]:
                    rec = done[branch][qid]
                    comp = done_comps[branch][qid]
                else:
                    rec = {**base_records[branch][qid], "extended_from_cap1024": False}
                    comp = base_completions[branch][qid]
                branch_recs.append(rec)
                branch_comps.append({"id": qid, "branch": branch, "completion": comp})
            merged_records[branch] = branch_recs
            merged_completions[branch] = branch_comps
            write_rows(out_dir / f"transfer-{branch}.jsonl", branch_recs)
            write_rows(out_dir / f"completions-{branch}.jsonl", branch_comps)

        report = {
            "run_fingerprint": run_fp,
            "base_run": str(base_dir),
            "base_run_fingerprint": base_report.get("run_fingerprint"),
            "revision": provenance.get("revision"),
            "gpu": provenance.get("gpu"),
            "cap": provenance.get("cap"),
            "questions_sha256": provenance.get("questions_sha256"),
            "total_questions": len(questions),
            "torch": provenance.get("torch"),
            "transformers": provenance.get("transformers"),
            "timing": "direct synchronized GPU generation (EOS unchanged from base_run, cap-hits re-run at target_cap)",
            "eos_determinism_check": eos_check,
            "extended_counts": {b: len(cap_targets[b]) for b in ("b0", "static")},
            "provenance": provenance,
            "branches": {},
        }
        for branch in ("b0", "static"):
            b_meta = dict(provenance["branches"][branch])
            b_meta["completed"] = len(merged_records[branch])
            b_meta["metrics"] = aggregate_metrics(merged_records[branch])
            b_meta["records_sha256"] = digest(merged_records[branch])
            report["branches"][branch] = b_meta
        report["paired_static_vs_b0"] = paired_stats(merged_records["static"], merged_records["b0"])
        write_json(out_dir / "report.json", report)
        return report, True
    finally:
        journal.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-run", type=Path, default=Path("runs/v8-static-a070-gsm1k-cap1024-r1"))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--target-cap", type=int, default=2048)
    parser.add_argument("--verify-eos", type=int, default=10)
    parser.add_argument("--gate-scale", type=float, default=None)
    parser.add_argument("--block-size", type=int, default=50)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.target_cap < 1 or args.verify_eos < 0 or args.block_size < 1:
        parser.error("Invalid numeric CLI argument")

    args.output.mkdir(parents=True, exist_ok=args.resume)
    with exclusive(args.output / ".cap_extend.lock"):
        base_report, questions, base_records, base_completions = load_base_run(args.base_run)
        q_sha = digest(questions)
        q_path = args.output / "questions.jsonl"
        if args.resume and q_path.exists():
            if digest(read_rows(q_path)) != q_sha:
                raise ValueError(f"Existing {q_path} does not match base run questions")
        else:
            write_rows(q_path, questions)

        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=True)
        gpu_name = torch.cuda.get_device_name()
        provenance = collect_provenance(
            tokenizer=tokenizer,
            gpu_name=gpu_name,
            cap=args.target_cap,
            block_size=args.block_size,
            questions_sha256=q_sha,
            questions_source=f"cap_extend:{args.base_run}",
            checkpoint=args.checkpoint,
            gate_scale=args.gate_scale,
        )
        provenance["base_run"] = str(args.base_run)
        provenance["base_run_fingerprint"] = base_report.get("run_fingerprint")
        provenance["verify_eos"] = int(args.verify_eos)
        provenance["script_sha256"] = file_hash(Path(__file__))
        run_fp = digest(provenance)

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, revision=REVISION, code_revision=REVISION, trust_remote_code=True,
            attn_implementation="sdpa", dtype=torch.bfloat16, device_map={"": "cuda"},
        ).eval()
        detach_v8(model)
        loaded_scale = load_for_inference(model, args.checkpoint, args.gate_scale)
        provenance["branches"]["static"]["gate_scale"] = loaded_scale

        def _warmup(branch: str):
            clear_v8_cache(model)
            if branch == "b0":
                with bypass_v8(model):
                    rollout(model, tokenizer, WARMUP_ROW, min(32, args.target_cap), sampling=None, copies=1)
            else:
                rollout(model, tokenizer, WARMUP_ROW, min(32, args.target_cap), sampling=None, copies=1)

        def _run_one(branch: str, row: dict):
            p_text = render_problem(tokenizer, row)
            clear_v8_cache(model)
            if branch == "b0":
                with bypass_v8(model):
                    res = rollout(model, tokenizer, row, args.target_cap, sampling=None, copies=1, prompt=p_text)[0]
            else:
                res = rollout(model, tokenizer, row, args.target_cap, sampling=None, copies=1, prompt=p_text)[0]
            rec = {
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
            }
            comp_text = tokenizer.decode(res["completion_ids"], skip_special_tokens=False)
            return rec, comp_text

        report, complete = extend_cap_hits(
            base_dir=args.base_run,
            base_report=base_report,
            questions=questions,
            base_records=base_records,
            base_completions=base_completions,
            provenance=provenance,
            run_fp=run_fp,
            run_one=_run_one,
            warmup_fn=_warmup,
            out_dir=args.output,
            verify_eos=args.verify_eos,
            block_size=args.block_size,
            stop_after=args.stop_after,
        )
        if not complete:
            print(f"[v8_cap_extend] Stopped cleanly before completion; resume with --resume --output {args.output}", flush=True)
            return
        print(
            f"[v8_cap_extend] Complete: b0={report['branches']['b0']['metrics']['overall']['correct']}/{len(questions)} "
            f"static={report['branches']['static']['metrics']['overall']['correct']}/{len(questions)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
