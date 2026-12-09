"""CPU dataset preparation for Track A: BBH-Unseen6, MMLU-Pro Reasoning 200, and GSM1k Sampling 100."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random

import pyarrow.parquet as pq

from ..common import digest, file_hash, read_rows, write_json, write_rows
from .v8_bench_data import download_and_verify, validate_questions
from .v8_grpo import GOLDEN_BBH_TASKS

MMLU_PRO_REPO = "TIGER-Lab/MMLU-Pro"
MMLU_PRO_REV = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
MMLU_PRO_FILE = "data/test-00000-of-00001.parquet"
MMLU_PRO_SHA256 = "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8"
MMLU_PRO_CATEGORIES = ("physics", "chemistry", "computer science", "engineering", "law")
OPTION_LETTERS = "ABCDEFGHIJ"


def prepare_bbh_unseen(
    out_dir: Path,
    *,
    bbh_path: Path = Path("runs/latent-pilot-v6/data/bbh.jsonl"),
    grpo_train_path: Path = Path("runs/v8-grpo-killtest-seed42/train-split.jsonl"),
    grpo_eval_path: Path = Path("runs/v8-grpo-killtest-seed42/eval-split.jsonl"),
):
    """Extract the 6 BBH tasks never seen in v8 GRPO training/eval (120 rows)."""
    seen_ids = set()
    for p in (grpo_train_path, grpo_eval_path):
        if p.exists():
            seen_ids.update(r["id"] for r in read_rows(p))

    rows = []
    for row in read_rows(bbh_path):
        if row.get("task") in GOLDEN_BBH_TASKS:
            continue
        if row["id"] in seen_ids:
            raise ValueError(f"Unseen BBH row {row['id']} overlapped GRPO splits")
        rows.append({
            "id": row["id"],
            "family": "bbh",
            "task": row["task"],
            "prompt": row["prompt"],
            "answer": row["answer"],
        })

    rows.sort(key=lambda r: (r["task"], r["id"]))
    validate_questions(rows)
    counts = dict(sorted(Counter(r["task"] for r in rows).items()))
    if len(counts) != 6 or any(v != 20 for v in counts.values()):
        raise ValueError(f"Expected 6 unseen BBH tasks x 20 rows, got {counts}")

    out_jsonl = out_dir / "bbh_unseen120.jsonl"
    write_rows(out_jsonl, rows)
    manifest = {
        "dataset": "bbh_unseen120",
        "source_file": str(bbh_path),
        "excluded_tasks": list(GOLDEN_BBH_TASKS),
        "task_counts": counts,
        "row_count": len(rows),
        "questions_sha256": digest(rows),
        "file_sha256": file_hash(out_jsonl),
    }
    write_json(out_dir / "bbh_unseen120-manifest.json", manifest)
    return rows, manifest


def format_mmlu_pro_prompt(question: str, options: list[str]) -> str:
    """Format an MMLU-Pro question and option list (A-J)."""
    if not 2 <= len(options) <= len(OPTION_LETTERS):
        raise ValueError(f"Unexpected MMLU-Pro option count: {len(options)}")
    lines = [f"{OPTION_LETTERS[i]}. {opt}" for i, opt in enumerate(options)]
    return f"{question.strip()}\n\nOptions:\n" + "\n".join(lines)


def select_mmlu_pro_reasoning(
    raw_items: list[dict],
    *,
    categories: tuple[str, ...] = MMLU_PRO_CATEGORIES,
    per_category: int = 40,
    seed: int = 42,
) -> list[dict]:
    """Deterministically sample `per_category` questions per category from MMLU-Pro."""
    by_cat = defaultdict(list)
    for item in raw_items:
        cat = item["category"]
        if cat in categories:
            by_cat[cat].append(item)

    rng = random.Random(seed)
    rows = []
    for cat in categories:
        pool = sorted(by_cat[cat], key=lambda x: int(x["question_id"]))
        if len(pool) < per_category:
            raise ValueError(f"Category {cat!r} has only {len(pool)} items < {per_category}")
        chosen = sorted(rng.sample(pool, per_category), key=lambda x: int(x["question_id"]))
        for item in chosen:
            ans = str(item["answer"]).strip().upper()
            idx = int(item["answer_index"])
            if OPTION_LETTERS[idx] != ans:
                raise ValueError(f"MMLU-Pro answer mismatch on question_id={item['question_id']}")
            rows.append({
                "id": f"mmlu_pro-{cat.replace(' ', '_')}-{int(item['question_id'])}",
                "family": "mmlu_pro",
                "category": cat,
                "question_id": int(item["question_id"]),
                "prompt": format_mmlu_pro_prompt(item["question"], list(item["options"])),
                "answer": ans,
                "num_options": len(item["options"]),
            })
    validate_questions(rows)
    return rows


def prepare_mmlu_pro_reasoning(parquet_path: Path, out_dir: Path, *, source_sha256: str, seed: int = 42):
    """Read pinned MMLU-Pro parquet, sample 200 reasoning questions, and write manifest."""
    raw_items = pq.read_table(
        parquet_path,
        columns=["question_id", "question", "options", "answer", "answer_index", "category"],
    ).to_pylist()
    rows = select_mmlu_pro_reasoning(raw_items, seed=seed)
    out_jsonl = out_dir / "mmlu_pro_reasoning200.jsonl"
    write_rows(out_jsonl, rows)
    manifest = {
        "dataset": "mmlu_pro_reasoning200",
        "source_repo": MMLU_PRO_REPO,
        "source_revision": MMLU_PRO_REV,
        "source_file": MMLU_PRO_FILE,
        "source_sha256": source_sha256,
        "seed": seed,
        "per_category": 40,
        "category_counts": dict(sorted(Counter(r["category"] for r in rows).items())),
        "row_count": len(rows),
        "questions_sha256": digest(rows),
        "file_sha256": file_hash(out_jsonl),
    }
    write_json(out_dir / "mmlu_pro_reasoning200-manifest.json", manifest)
    return rows, manifest


def prepare_gsm1k_sample100(
    out_dir: Path,
    *,
    gsm1k_path: Path = Path("runs/v8-eval-datasets/gsm1k.jsonl"),
    base_b0_path: Path = Path("runs/v8-static-a070-gsm1k-cap1024-r1/transfer-b0.jsonl"),
    cap_hits: int = 25,
    finished: int = 75,
    seed: int = 42,
):
    """Build deterministic stratified 100-question GSM1k subset (25 b0 cap-hits + 75 b0 finished)."""
    q_rows = read_rows(gsm1k_path)
    b0_map = {r["id"]: r for r in read_rows(base_b0_path)}
    cap_pool = sorted([r for r in q_rows if b0_map[r["id"]]["stop_reason"] == "token_cap"], key=lambda r: r["id"])
    fin_pool = sorted([r for r in q_rows if b0_map[r["id"]]["stop_reason"] != "token_cap"], key=lambda r: r["id"])
    rng = random.Random(seed)
    chosen = rng.sample(cap_pool, cap_hits) + rng.sample(fin_pool, finished)
    order_pos = {r["id"]: idx for idx, r in enumerate(q_rows)}
    chosen.sort(key=lambda r: order_pos[r["id"]])
    validate_questions(chosen)

    out_jsonl = out_dir / "gsm1k_sample100.jsonl"
    write_rows(out_jsonl, chosen)
    manifest = {
        "dataset": "gsm1k_sample100",
        "source_questions": str(gsm1k_path),
        "source_base_b0": str(base_b0_path),
        "seed": seed,
        "b0_cap_hit_count": cap_hits,
        "b0_finished_count": finished,
        "row_count": len(chosen),
        "questions_sha256": digest(chosen),
        "file_sha256": file_hash(out_jsonl),
    }
    write_json(out_dir / "gsm1k_sample100-manifest.json", manifest)
    return chosen, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/v8-eval-datasets"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    _, bbh_m = prepare_bbh_unseen(args.output)
    mmlu_src = download_and_verify(MMLU_PRO_REPO, MMLU_PRO_FILE, MMLU_PRO_REV, MMLU_PRO_SHA256)
    _, mmlu_m = prepare_mmlu_pro_reasoning(mmlu_src, args.output, source_sha256=MMLU_PRO_SHA256)
    _, gsm_m = prepare_gsm1k_sample100(args.output)

    print(f"[v8_track_a_data] bbh_unseen120: n={bbh_m['row_count']} sha256={bbh_m['questions_sha256']}", flush=True)
    print(f"[v8_track_a_data] mmlu_pro_reasoning200: n={mmlu_m['row_count']} sha256={mmlu_m['questions_sha256']}", flush=True)
    print(f"[v8_track_a_data] gsm1k_sample100: n={gsm_m['row_count']} sha256={gsm_m['questions_sha256']}", flush=True)


if __name__ == "__main__":
    main()
