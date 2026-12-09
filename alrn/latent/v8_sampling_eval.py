"""Paired multi-seed sampling evaluation (temperature > 0) for v8-static vs b0."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..__main__ import exclusive
from ..common import digest, file_hash, read_rows, write_json, write_rows
from .scoring import render_problem, rollout
from .v8_bench_analysis import _bootstrap_metric_stats, summarize_branch
from .v8_bench_data import validate_questions
from .v8_infer import DEFAULT_CHECKPOINT, MODEL_ID, REVISION, load_for_inference
from .v8_pilot import WARMUP_ROW, PilotJournal, collect_provenance
from .v8_scratchpad import bypass_v8, clear_v8_cache, detach_v8


def analyze_sampling_records(
    static_rows: list[dict],
    b0_rows: list[dict],
    *,
    seeds: tuple[int, ...],
    draws: int = 10000,
    boot_seed: int = 42,
) -> dict:
    """Compute mean@k, pass@k, per-question seed consistency, and cluster bootstrap 95% CIs."""
    s_by_q = defaultdict(dict)
    b_by_q = defaultdict(dict)
    for r in static_rows:
        s_by_q[r["base_id"]][int(r["sample_seed"])] = r
    for r in b0_rows:
        b_by_q[r["base_id"]][int(r["sample_seed"])] = r

    if s_by_q.keys() != b_by_q.keys():
        raise ValueError("Mismatched base question IDs in sampling records")
    qids = sorted(s_by_q.keys())
    k = len(seeds)
    for qid in qids:
        if sorted(s_by_q[qid].keys()) != sorted(seeds) or sorted(b_by_q[qid].keys()) != sorted(seeds):
            raise ValueError(f"Incomplete seeds for question {qid}")

    s_cor = np.array([np.mean([int(bool(s_by_q[q][s]["correct"])) for s in seeds]) for q in qids], dtype=np.float64)
    b_cor = np.array([np.mean([int(bool(b_by_q[q][s]["correct"])) for s in seeds]) for q in qids], dtype=np.float64)
    s_tok = np.array([np.mean([float(s_by_q[q][s]["total_completion_tokens"]) for s in seeds]) for q in qids], dtype=np.float64)
    b_tok = np.array([np.mean([float(b_by_q[q][s]["total_completion_tokens"]) for s in seeds]) for q in qids], dtype=np.float64)
    s_sec = np.array([np.mean([float(s_by_q[q][s]["seconds"]) for s in seeds]) for q in qids], dtype=np.float64)
    b_sec = np.array([np.mean([float(b_by_q[q][s]["seconds"]) for s in seeds]) for q in qids], dtype=np.float64)

    s_pass = np.array([float(any(s_by_q[q][s]["correct"] for s in seeds)) for q in qids], dtype=np.float64)
    b_pass = np.array([float(any(b_by_q[q][s]["correct"] for s in seeds)) for q in qids], dtype=np.float64)

    rng = np.random.default_rng(boot_seed)
    idx = rng.integers(len(qids), size=(draws, len(qids)))
    boot = _bootstrap_metric_stats(s_cor, b_cor, s_tok, b_tok, s_sec, b_sec, idx)
    pass_deltas = (s_pass[idx] - b_pass[idx]).mean(axis=1)
    boot["pass_at_k_delta"] = {
        "static": float(s_pass.mean()),
        "b0": float(b_pass.mean()),
        "point": float(s_pass.mean() - b_pass.mean()),
        "ci95": [float(x) for x in np.quantile(pass_deltas, [0.025, 0.975])],
    }
    boot["unit"] = "question_cluster"
    boot["questions"] = len(qids)
    boot["k"] = k
    boot["draws"] = draws
    boot["seed"] = boot_seed

    def _consistency(by_q):
        all_ok = sum(all(by_q[q][s]["correct"] for s in seeds) for q in qids)
        none_ok = sum(not any(by_q[q][s]["correct"] for s in seeds) for q in qids)
        return {
            "all_correct": all_ok,
            "mixed": len(qids) - all_ok - none_ok,
            "all_wrong": none_ok,
        }

    return {
        "n_questions": len(qids),
        "k_seeds": list(seeds),
        "n_rollouts_per_branch": len(static_rows),
        "b0": {**summarize_branch(b0_rows), "pass_at_k": float(b_pass.mean()), "consistency": _consistency(b_by_q)},
        "static": {**summarize_branch(static_rows), "pass_at_k": float(s_pass.mean()), "consistency": _consistency(s_by_q)},
        "bootstrap": boot,
    }


def run_sampling_eval(
    *,
    rows: list[dict],
    seeds: tuple[int, ...],
    provenance: dict,
    run_fp: str,
    run_one,
    warmup_fn,
    out_dir: Path,
    block_size: int = 25,
    stop_after: int | None = None,
):
    """Run paired multi-seed sampling rollouts with SQLite journaling and block alternation."""
    expanded = []
    for s in seeds:
        for row in rows:
            expanded.append({
                **row,
                "base_id": row["id"],
                "sample_seed": int(s),
                "id": f"{row['id']}#s{s}",
            })

    journal = PilotJournal(out_dir / "progress.sqlite", run_fp, provenance)
    try:
        done = {b: journal.load_done(b) for b in ("b0", "static")}
        done_comps = {b: journal.load_completions(b) for b in ("b0", "static")}
        total_rollouts = 2 * len(expanded)
        already_done = sum(len(done[b]) for b in ("b0", "static"))

        if total_rollouts - already_done > 0 and warmup_fn is not None:
            for b in ("b0", "static"):
                warmup_fn(b)

        new_count = 0
        new_elapsed = 0.0
        for block_idx, start in enumerate(range(0, len(expanded), block_size)):
            block = expanded[start:start + block_size]
            order = ("b0", "static") if block_idx % 2 == 0 else ("static", "b0")
            for b in order:
                for item in block:
                    rid = item["id"]
                    if rid in done[b]:
                        continue
                    rec, comp_text = run_one(b, item)
                    rec = {
                        **rec,
                        "id": rid,
                        "base_id": item["base_id"],
                        "sample_seed": item["sample_seed"],
                        "run_fingerprint": run_fp,
                        "branch": b,
                    }
                    journal.record(b, rec, comp_text)
                    done[b][rid] = rec
                    done_comps[b][rid] = comp_text
                    new_count += 1
                    new_elapsed += float(rec["seconds"])

                    n_b = len(done[b])
                    if n_b % 25 == 0 or n_b == len(expanded):
                        recs_b = list(done[b].values())
                        acc_b = sum(r["correct"] for r in recs_b) / len(recs_b)
                        med_b = median(r["thinking_tokens"] for r in recs_b)
                        caps_b = sum(r["stop_reason"] == "token_cap" for r in recs_b)
                        invs_b = sum(r["format_status"] == "invalid_thinking" for r in recs_b)
                        print(
                            f"  [sampling {b:7s} {n_b:3d}/{len(expanded)}] acc={acc_b*100:5.1f}% "
                            f"med_think={med_b:6.1f} cap={caps_b} inv={invs_b}",
                            flush=True,
                        )
                    if (already_done + new_count) % 50 == 0 and new_count > 0:
                        rem = total_rollouts - (already_done + new_count)
                        eta_min = (new_elapsed / new_count) * rem / 60.0
                        print(
                            f"  [ETA] done={already_done + new_count}/{total_rollouts} "
                            f"mean_sec={new_elapsed / new_count:.2f}s remaining={rem} eta={eta_min:.1f}m",
                            flush=True,
                        )
                    if stop_after is not None and new_count >= stop_after:
                        write_json(
                            out_dir / "progress.json",
                            {
                                "run_fingerprint": run_fp,
                                "completed": {b: len(done[b]) for b in ("b0", "static")},
                                "total_per_branch": len(expanded),
                            },
                        )
                        return None, False

        complete = all(len(done[b]) == len(expanded) for b in ("b0", "static"))
        if not complete:
            return None, False

        ordered = {}
        for b in ("b0", "static"):
            ordered[b] = [done[b][item["id"]] for item in expanded]
            write_rows(out_dir / f"transfer-{b}.jsonl", ordered[b])
            write_rows(
                out_dir / f"completions-{b}.jsonl",
                [{"id": item["id"], "branch": b, "completion": done_comps[b][item["id"]]} for item in expanded],
            )

        analysis = analyze_sampling_records(ordered["static"], ordered["b0"], seeds=seeds)
        report = {
            "run_fingerprint": run_fp,
            "provenance": provenance,
            "analysis": analysis,
        }
        write_json(out_dir / "analysis.json", analysis)
        write_json(out_dir / "report.json", report)
        return report, True
    finally:
        journal.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--cap", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--gate-scale", type=float, default=None)
    parser.add_argument("--block-size", type=int, default=25)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=args.resume)
    with exclusive(args.output / ".sampling.lock"):
        rows = validate_questions(read_rows(args.questions))
        q_sha = digest(rows)
        q_path = args.output / "questions.jsonl"
        if args.resume and q_path.exists():
            if digest(read_rows(q_path)) != q_sha:
                raise ValueError(f"Existing {q_path} does not match manifest")
        else:
            write_rows(q_path, rows)

        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=True)
        gpu_name = torch.cuda.get_device_name()
        provenance = collect_provenance(
            tokenizer=tokenizer,
            gpu_name=gpu_name,
            cap=args.cap,
            block_size=args.block_size,
            questions_sha256=q_sha,
            questions_source=str(args.questions),
            checkpoint=args.checkpoint,
            gate_scale=args.gate_scale,
        )
        provenance["decoding"] = "sampling"
        provenance["sampling"] = {"temperature": args.temperature, "top_p": args.top_p, "top_k": 0}
        provenance["sample_seeds"] = [int(s) for s in args.seeds]
        provenance["script_sha256"] = file_hash(Path(__file__))
        run_fp = digest(provenance)

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, revision=REVISION, code_revision=REVISION, trust_remote_code=True,
            attn_implementation="sdpa", dtype=torch.bfloat16, device_map={"": "cuda"},
        ).eval()
        detach_v8(model)
        loaded_scale = load_for_inference(model, args.checkpoint, args.gate_scale)
        provenance["branches"]["static"]["gate_scale"] = loaded_scale
        sampling_cfg = {"temperature": args.temperature, "top_p": args.top_p, "top_k": 0}

        def _warmup(branch: str):
            clear_v8_cache(model)
            if branch == "b0":
                with bypass_v8(model):
                    rollout(model, tokenizer, WARMUP_ROW, min(32, args.cap), sampling=None, copies=1)
            else:
                rollout(model, tokenizer, WARMUP_ROW, min(32, args.cap), sampling=None, copies=1)

        def _run_one(branch: str, item: dict):
            seed = int(item["sample_seed"])
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            p_text = render_problem(tokenizer, item)
            clear_v8_cache(model)
            if branch == "b0":
                with bypass_v8(model):
                    res = rollout(model, tokenizer, item, args.cap, sampling=sampling_cfg, copies=1, prompt=p_text)[0]
            else:
                res = rollout(model, tokenizer, item, args.cap, sampling=sampling_cfg, copies=1, prompt=p_text)[0]
            rec = {
                "id": item["id"],
                "family": item["family"],
                "correct": bool(res["correct"]),
                "answer": res["answer"],
                "expected": item["answer"],
                "thinking_tokens": int(res["thinking_tokens"]),
                "total_completion_tokens": int(res["output_tokens"]),
                "format_status": res["format_status"],
                "stop_reason": res["stop_reason"],
                "seconds": float(res["seconds"]),
            }
            comp_text = tokenizer.decode(res["completion_ids"], skip_special_tokens=False)
            return rec, comp_text

        report, complete = run_sampling_eval(
            rows=rows,
            seeds=tuple(int(s) for s in args.seeds),
            provenance=provenance,
            run_fp=run_fp,
            run_one=_run_one,
            warmup_fn=_warmup,
            out_dir=args.output,
            block_size=args.block_size,
            stop_after=args.stop_after,
        )
        if not complete:
            print(f"[v8_sampling_eval] Stopped cleanly; resume with --resume --output {args.output}", flush=True)
            return
        an = report["analysis"]
        ci = an["bootstrap"]["accuracy_delta"]
        print(
            f"[v8_sampling_eval] mean@{len(args.seeds)}: b0={an['b0']['accuracy']*100:.2f}% "
            f"static={an['static']['accuracy']*100:.2f}% delta={ci['point']*100:+.2f}% "
            f"CI95=[{ci['ci95'][0]*100:+.2f}%, {ci['ci95'][1]*100:+.2f}%]",
            flush=True,
        )


if __name__ == "__main__":
    main()
