"""Direct, paired GPU pilot with run provenance, SQLite journaling, resume, and block alternation."""

import argparse
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import random
import sqlite3
from statistics import median
import subprocess
import time

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..__main__ import exclusive
from ..common import canonical, digest, file_hash, read_json, read_rows, write_json, write_rows
from .scoring import GRADER_VERSION, render_problem, rollout
from .v8_bench_data import validate_questions
from .v8_data import build_v8_dataset
from .v8_infer import DEFAULT_CHECKPOINT, MODEL_ID, REVISION, load_for_inference
from .v8_scratchpad import bypass_v8, clear_v8_cache, detach_v8
from .v8_sft import evaluate_counterfactual_swaps
from .v8_transfer import eval_split, paired_stats

CORE_CODE_FILES = (
    "alrn/common.py",
    "alrn/data.py",
    "alrn/latent/scoring.py",
    "alrn/latent/v8_bench_analysis.py",
    "alrn/latent/v8_bench_data.py",
    "alrn/latent/v8_infer.py",
    "alrn/latent/v8_pilot.py",
    "alrn/latent/v8_scratchpad.py",
    "alrn/latent/v8_transfer.py",
)

WARMUP_ROW = {
    "id": "_warmup",
    "family": "gsm8k",
    "prompt": "What is 2 + 2?",
    "answer": "4",
}


def previous_records(directory, report, rows):
    previous = read_json(directory / "report.json")
    for key in ("questions_sha256", "cap", "revision", "gpu"):
        if previous[key] != report[key]:
            raise ValueError(f"Previous pilot differs in {key}")
    records = read_rows(directory / "transfer-static.jsonl")
    recorded_hash = previous["branches"]["static"].get("records_sha256")
    if recorded_hash is not None and digest(records) != recorded_hash:
        raise ValueError("Previous candidate records changed")
    if [r["id"] for r in records] != [r["id"] for r in rows]:
        raise ValueError("Previous candidate records do not match pilot questions")
    return records


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def _worktree_file_hashes() -> dict[str, str]:
    paths = set(CORE_CODE_FILES)
    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "-uall"], text=True, stderr=subprocess.DEVNULL
        )
        for line in status.splitlines():
            if len(line) < 4:
                continue
            rel = line[3:].strip()
            if " -> " in rel:
                rel = rel.split(" -> ", 1)[1].strip()
            if rel.startswith(("runs/", ".codegraph/")):
                continue
            paths.add(rel)
    except Exception:
        pass
    hashes = {}
    for rel in sorted(paths):
        p = Path(rel)
        if p.is_file():
            hashes[rel] = file_hash(p)
    return hashes


def collect_provenance(
    *,
    tokenizer,
    gpu_name: str,
    cap: int,
    block_size: int,
    questions_sha256: str,
    questions_source: str,
    checkpoint: Path,
    gate_scale: float | None,
):
    manifest_path = checkpoint / "manifest.json"
    weights_path = checkpoint / "v8_scratchpad.safetensors"
    manifest = read_json(manifest_path)
    cfg = dict(manifest["v8"])
    resolved_scale = float(cfg.get("gate_scale", 1.0) if gate_scale is None else gate_scale)
    scoring_path = Path(__file__).with_name("scoring.py")
    return {
        "git_commit": _git_commit(),
        "worktree_file_hashes": _worktree_file_hashes(),
        "model_id": MODEL_ID,
        "revision": REVISION,
        "tokenizer_sha256": digest({
            "chat_template": getattr(tokenizer, "chat_template", None),
            "eos_token_id": getattr(tokenizer, "eos_token_id", None),
            "pad_token_id": getattr(tokenizer, "pad_token_id", None),
            "vocab_size": len(tokenizer),
        }),
        "prompt_template_sha256": digest({
            "chat_template": getattr(tokenizer, "chat_template", None),
            "numeric_suffix": "\nAfter thinking, give only the final answer.",
            "enable_thinking": True,
        }),
        "grader_version": GRADER_VERSION,
        "grader_sha256": file_hash(scoring_path) if scoring_path.is_file() else "missing",
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "transformers": transformers.__version__,
        "gpu": gpu_name,
        "dtype": "bfloat16",
        "batch_size": 1,
        "decoding": "greedy",
        "enable_thinking": True,
        "timing": "synchronized GPU generation",
        "cap": int(cap),
        "block_size": int(block_size),
        "questions_sha256": questions_sha256,
        "questions_source": questions_source,
        "branches": {
            "b0": {"mode": "b0"},
            "static": {
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": file_hash(weights_path),
                "manifest_sha256": file_hash(manifest_path),
                "gate_scale": resolved_scale,
                "v8": cfg,
            },
        },
    }


class PilotJournal:
    """SQLite per-problem journal keyed by run fingerprint for crash-safe resume."""

    def __init__(self, path: Path, fingerprint: str, metadata: dict):
        self.path = path
        self.fingerprint = fingerprint
        self.conn = sqlite3.connect(path)
        self.conn.execute("CREATE TABLE IF NOT EXISTS provenance (fingerprint TEXT PRIMARY KEY, metadata TEXT NOT NULL)")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS result ("
            "branch TEXT NOT NULL, id TEXT NOT NULL, fingerprint TEXT NOT NULL, row TEXT NOT NULL, "
            "PRIMARY KEY (branch, id))"
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS completion ("
            "branch TEXT NOT NULL, id TEXT NOT NULL, fingerprint TEXT NOT NULL, text TEXT NOT NULL, "
            "PRIMARY KEY (branch, id))"
        )
        prior = self.conn.execute("SELECT fingerprint FROM provenance").fetchone()
        if prior is None:
            with self.conn:
                self.conn.execute("INSERT INTO provenance VALUES (?, ?)", (fingerprint, canonical(metadata)))
        elif prior[0] != fingerprint:
            raise ValueError(
                f"Run fingerprint mismatch in {path}: stored {prior[0][:12]} != current {fingerprint[:12]}"
            )

    def close(self):
        self.conn.close()

    def load_done(self, branch: str) -> dict[str, dict]:
        done = {}
        for qid, fp, raw_row in self.conn.execute(
            "SELECT id, fingerprint, row FROM result WHERE branch = ?", (branch,)
        ):
            if fp != self.fingerprint:
                raise ValueError(f"Record ({branch}, {qid}) has mismatched fingerprint {fp}")
            done[qid] = json.loads(raw_row)
        return done

    def load_completions(self, branch: str) -> dict[str, str]:
        out = {}
        for qid, fp, text in self.conn.execute(
            "SELECT id, fingerprint, text FROM completion WHERE branch = ?", (branch,)
        ):
            if fp != self.fingerprint:
                raise ValueError(f"Completion ({branch}, {qid}) has mismatched fingerprint {fp}")
            out[qid] = text
        return out

    def record(self, branch: str, row: dict, completion_text: str):
        with self.conn:
            self.conn.execute(
                "INSERT INTO result VALUES (?, ?, ?, ?)",
                (branch, row["id"], self.fingerprint, canonical(row)),
            )
            self.conn.execute(
                "INSERT INTO completion VALUES (?, ?, ?, ?)",
                (branch, row["id"], self.fingerprint, completion_text),
            )


def aggregate_metrics(records: list[dict]) -> dict:
    def _agg(items):
        n = len(items)
        if not n:
            return {}
        nc = sum(r["correct"] for r in items)
        tot = sum(r["total_completion_tokens"] for r in items)
        secs = sorted(r["seconds"] for r in items)
        return {
            "n": n,
            "accuracy": nc / n,
            "correct": nc,
            "invalid_thinking": sum(r["format_status"] == "invalid_thinking" for r in items),
            "cap_hits": sum(r["stop_reason"] == "token_cap" for r in items),
            "median_thinking_tokens": float(median([r["thinking_tokens"] for r in items])),
            "median_total_completion_tokens": float(median([r["total_completion_tokens"] for r in items])),
            "total_completion_tokens": int(tot),
            "tokens_per_correct": float(tot / nc) if nc else None,
            "mean_seconds": float(np.mean(secs)),
            "p50_seconds": float(np.percentile(secs, 50)),
            "p95_seconds": float(np.percentile(secs, 95)),
        }

    by_fam = defaultdict(list)
    for r in records:
        by_fam[r["family"]].append(r)
    return {"overall": _agg(records), "by_family": {k: _agg(by_fam[k]) for k in sorted(by_fam)}}


def _build_progress_payload(provenance: dict, run_fingerprint: str, done: dict[str, dict], rows: list[dict], branches):
    payload = {
        "run_fingerprint": run_fingerprint,
        "revision": provenance.get("revision"),
        "gpu": provenance.get("gpu"),
        "cap": provenance.get("cap"),
        "questions_sha256": provenance.get("questions_sha256"),
        "total_questions": len(rows),
        "torch": provenance.get("torch"),
        "transformers": provenance.get("transformers"),
        "timing": provenance.get("timing"),
        "provenance": provenance,
        "branches": {},
    }
    row_order = [r["id"] for r in rows]
    for name in branches:
        branch_meta = dict(provenance["branches"][name])
        ordered = [done[name][qid] for qid in row_order if qid in done[name]]
        branch_meta["completed"] = len(ordered)
        branch_meta["metrics"] = aggregate_metrics(ordered) if ordered else {}
        payload["branches"][name] = branch_meta
    return payload


def run_paired_blocks(
    *,
    rows: list[dict],
    branches: tuple[str, ...],
    journal: PilotJournal,
    provenance: dict,
    run_one,
    warmup_fn,
    out_dir: Path,
    block_size: int = 50,
    stop_after: int | None = None,
):
    """Execute sequential paired rollouts alternating branch order per block with periodic journal/progress updates."""
    done = {b: journal.load_done(b) for b in branches}
    total_rollouts = len(branches) * len(rows)
    already_done = sum(len(done[b]) for b in branches)
    pending_total = total_rollouts - already_done

    if pending_total > 0 and warmup_fn is not None:
        for b in branches:
            warmup_fn(b)

    new_count = 0
    new_elapsed = 0.0
    for block_idx, start in enumerate(range(0, len(rows), block_size)):
        block_rows = rows[start:start + block_size]
        order = branches if block_idx % 2 == 0 else tuple(reversed(branches))
        for b in order:
            ran_in_block = False
            for row in block_rows:
                qid = row["id"]
                if qid in done[b]:
                    continue
                rec, completion_text = run_one(b, row)
                rec = {**rec, "run_fingerprint": journal.fingerprint, "branch": b}
                for extra in ("template_id", "instance", "original_id", "original_in_math400", "task", "category"):
                    if extra in row and extra not in rec:
                        rec[extra] = row[extra]
                journal.record(b, rec, completion_text)
                done[b][qid] = rec
                ran_in_block = True
                new_count += 1
                new_elapsed += float(rec["seconds"])

                n_b = len(done[b])
                if n_b % 25 == 0:
                    write_json(
                        out_dir / "progress.json",
                        _build_progress_payload(provenance, journal.fingerprint, done, rows, branches),
                    )
                    recs_b = list(done[b].values())
                    acc = sum(r["correct"] for r in recs_b) / len(recs_b)
                    med = median(r["thinking_tokens"] for r in recs_b)
                    caps = sum(r["stop_reason"] == "token_cap" for r in recs_b)
                    invs = sum(r["format_status"] == "invalid_thinking" for r in recs_b)
                    print(
                        f"  [pilot {b:7s} {n_b:4d}/{len(rows)}] acc={acc*100:5.1f}% "
                        f"med_think={med:6.1f} cap={caps} inv={invs}",
                        flush=True,
                    )
                if n_b % 50 == 0 and new_count > 0:
                    rem = total_rollouts - sum(len(done[x]) for x in branches)
                    eta_min = (new_elapsed / new_count) * rem / 60.0
                    print(
                        f"  [ETA] done={already_done + new_count}/{total_rollouts} "
                        f"mean_sec={new_elapsed / new_count:.2f}s remaining={rem} eta={eta_min:.1f}m",
                        flush=True,
                    )
                if stop_after is not None and new_count >= stop_after:
                    write_json(
                        out_dir / "progress.json",
                        _build_progress_payload(provenance, journal.fingerprint, done, rows, branches),
                    )
                    return done, False
            if ran_in_block and len(done[b]) % 25 != 0:
                write_json(
                    out_dir / "progress.json",
                    _build_progress_payload(provenance, journal.fingerprint, done, rows, branches),
                )

    complete = all(len(done[b]) == len(rows) and all(r["id"] in done[b] for r in rows) for b in branches)
    return done, complete


def _load_math400(per_family: int) -> list[dict]:
    rng = random.Random(42)
    rows = []
    for name in ("gsm_test", "svamp"):
        pool = read_rows(Path("runs/latent-pilot-v6/data") / f"{name}.jsonl")
        rows.extend(rng.sample(pool, per_family))
    return rows


def _run_loop_probe(args):
    args.output.mkdir(parents=True, exist_ok=False)
    sft = Path("runs/v8-sft-pilot-seed42")
    data = args.output / "data"
    build_v8_dataset(data, split_seed=20261208, train_size=8, calibration_size=8,
                     dev_size=8, test_size=2 * args.per_family)
    rows = read_rows(data / "test.jsonl")
    seen = {r["fingerprint"] for split in ("train", "test", "dev", "calibration")
            for r in read_rows(sft / "data" / f"{split}.jsonl")}
    if any(row["fingerprint"] in seen for row in rows):
        raise ValueError("Probe overlaps the original SFT dataset")
    branches = {"static": args.checkpoint, "v8_t0": sft / "v8_t0/checkpoint",
                "v8_t1": sft / "v8_t1/checkpoint"}
    write_rows(args.output / "questions.jsonl", rows)
    report = {"revision": REVISION, "gpu": torch.cuda.get_device_name(), "cap": args.cap,
              "questions_sha256": digest(rows), "torch": str(torch.__version__),
              "transformers": transformers.__version__, "timing": "synchronized GPU generation", "branches": {}}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION, code_revision=REVISION, trust_remote_code=True,
        attn_implementation="sdpa", dtype=torch.bfloat16, device_map={"": "cuda"},
    ).eval()
    records = {}
    for name, ckpt in branches.items():
        detach_v8(model)
        info = {}
        info["gate_scale"] = load_for_inference(model, ckpt, args.gate_scale if name == "static" else None)
        info["manifest_sha256"] = file_hash(ckpt / "manifest.json")
        info["checkpoint_sha256"] = file_hash(ckpt / "v8_scratchpad.safetensors")
        records[name], info["metrics"] = eval_split(model, tokenizer, rows, branch_name=name,
                                                     cap=args.cap, out_dir=args.output)
        info["records_sha256"] = digest(records[name])
        report["branches"][name] = info
        write_json(args.output / "progress.json", report)
    report["paired_t1_vs_t0"] = paired_stats(records["v8_t1"], records["v8_t0"])
    report["swaps"] = evaluate_counterfactual_swaps(
        model, tokenizer, read_rows(data / "counterfactual-test.jsonl"), branch_name="v8_t1",
        swap_layers=model._v8_state["layers"], cap=args.cap, seed=42, out_dir=args.output,
    )
    write_json(args.output / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--previous", type=Path, help="Compare the candidate with a completed matching pilot")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--per-family", type=int, default=200)
    parser.add_argument("--questions", type=Path, default=None, help="JSONL question manifest to evaluate in order")
    parser.add_argument("--cap", type=int, default=2048)
    parser.add_argument("--gate-scale", type=float, help="Override the deployment checkpoint scale")
    parser.add_argument("--block-size", type=int, default=50, help="Alternate branch order every N questions")
    parser.add_argument("--resume", action="store_true", help="Resume an incomplete run from progress.sqlite")
    parser.add_argument("--stop-after", type=int, default=None, help="Stop cleanly after N new rollouts (testing)")
    parser.add_argument("--loop-probe", action="store_true")
    args = parser.parse_args()

    if args.cap < 1:
        parser.error("--cap must be >= 1")
    if args.block_size < 1:
        parser.error("--block-size must be >= 1")
    if args.stop_after is not None and args.stop_after < 1:
        parser.error("--stop-after must be >= 1")
    if args.questions is not None and args.loop_probe:
        parser.error("--questions cannot be combined with --loop-probe")
    if args.questions is None and not 1 <= args.per_family <= 200:
        parser.error("--per-family must be 1..200")
    if args.loop_probe and args.per_family < 8:
        parser.error("slot swaps need at least two donors per family/depth; use --per-family >= 8")

    if args.loop_probe:
        _run_loop_probe(args)
        return

    args.output.mkdir(parents=True, exist_ok=args.resume)
    with exclusive(args.output / ".pilot.lock"):
        if args.questions is not None:
            rows = validate_questions(read_rows(args.questions))
            questions_source = str(args.questions)
        else:
            rows = _load_math400(args.per_family)
            questions_source = f"math400:per_family={args.per_family}"

        q_path = args.output / "questions.jsonl"
        q_sha = digest(rows)
        if args.resume and q_path.exists():
            if digest(read_rows(q_path)) != q_sha:
                raise ValueError(f"Existing {q_path} does not match current question manifest")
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
            questions_source=questions_source,
            checkpoint=args.checkpoint,
            gate_scale=args.gate_scale,
        )
        run_fp = digest(provenance)
        previous_rows = previous_records(args.previous, {
            "questions_sha256": q_sha,
            "cap": args.cap,
            "revision": REVISION,
            "gpu": gpu_name,
        }, rows) if args.previous else None

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, revision=REVISION, code_revision=REVISION, trust_remote_code=True,
            attn_implementation="sdpa", dtype=torch.bfloat16, device_map={"": "cuda"},
        ).eval()
        detach_v8(model)
        loaded_scale = load_for_inference(model, args.checkpoint, args.gate_scale)
        provenance["branches"]["static"]["gate_scale"] = loaded_scale

        journal = PilotJournal(args.output / "progress.sqlite", run_fp, provenance)
        try:
            def _warmup(branch: str):
                clear_v8_cache(model)
                if branch == "b0":
                    with bypass_v8(model):
                        rollout(model, tokenizer, WARMUP_ROW, min(32, args.cap), sampling=None, copies=1)
                else:
                    rollout(model, tokenizer, WARMUP_ROW, min(32, args.cap), sampling=None, copies=1)

            def _run_one(branch: str, row: dict):
                p_text = render_problem(tokenizer, row)
                clear_v8_cache(model)
                if branch == "b0":
                    with bypass_v8(model):
                        res = rollout(model, tokenizer, row, args.cap, sampling=None, copies=1, prompt=p_text)[0]
                else:
                    res = rollout(model, tokenizer, row, args.cap, sampling=None, copies=1, prompt=p_text)[0]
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

            done, complete = run_paired_blocks(
                rows=rows,
                branches=("b0", "static"),
                journal=journal,
                provenance=provenance,
                run_one=_run_one,
                warmup_fn=_warmup,
                out_dir=args.output,
                block_size=args.block_size,
                stop_after=args.stop_after,
            )
            if not complete:
                print(f"[v8_pilot] Stopped cleanly before completion; resume with --resume --output {args.output}", flush=True)
                return

            ordered_records = {}
            report = _build_progress_payload(provenance, run_fp, done, rows, ("b0", "static"))
            for name in ("b0", "static"):
                ordered_records[name] = [done[name][r["id"]] for r in rows]
                write_rows(args.output / f"transfer-{name}.jsonl", ordered_records[name])
                comp_map = journal.load_completions(name)
                write_rows(
                    args.output / f"completions-{name}.jsonl",
                    [{"id": r["id"], "branch": name, "completion": comp_map[r["id"]]} for r in rows],
                )
                report["branches"][name]["records_sha256"] = digest(ordered_records[name])

            report["paired_static_vs_b0"] = paired_stats(ordered_records["static"], ordered_records["b0"])
            if previous_rows is not None:
                report["previous"] = str(args.previous)
                report["paired_static_vs_previous"] = paired_stats(ordered_records["static"], previous_rows)
            write_json(args.output / "report.json", report)
        finally:
            journal.close()


if __name__ == "__main__":
    main()
