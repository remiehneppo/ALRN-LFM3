"""CPU dataset preparation, pinning, deduplication, and validation for v8-static generalization."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
import re
import unicodedata

from huggingface_hub import hf_hub_download
import pyarrow.ipc as ipc

from ..common import digest, file_hash, read_rows, write_json, write_rows
from .scoring import CHOICE_FAMILIES, NUMERIC_FAMILIES, number
from .v8_grpo import build_splits

GSM1K_REPO = "ScaleAI/gsm1k"
GSM1K_REV = "bc09569d09a614b9b530edc7f076fb214ac10493"
GSM1K_FILE = "data/test/data-00000-of-00001.arrow"
GSM1K_SHA256 = "bf7b848f2badbdcb138d6fbc1f246a1902337ce4c00cc079e4f35baf8ed10764"

GSM_SYMBOLIC_REPO = "apple/GSM-Symbolic"
GSM_SYMBOLIC_REV = "93b5b3758d9d9841ffe81d6cd2ae2b030685b078"
GSM_SYMBOLIC_FILE = "main/test.jsonl"
GSM_SYMBOLIC_SHA256 = "945055837b232bd9b56827b1e3a5aa019075f29e8ba4669d9a9df8b4439a291f"

_NUM_LITERAL_RE = re.compile(r"(?<![A-Za-z0-9_])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9_])")
_TOKEN_RE = re.compile(r"[a-z0-9]+|[^\w\s]")


def canonicalize_numeric_gold(raw) -> str:
    """Normalize integer, negative, or decimal gold targets into canonical numeric strings."""
    if isinstance(raw, bool) or raw is None:
        raise ValueError(f"Unsupported gold type: {type(raw).__name__}")
    if isinstance(raw, int):
        return str(raw)
    if isinstance(raw, float):
        if not math.isfinite(raw):
            raise ValueError(f"Non-finite float gold: {raw}")
        text = repr(raw)
    elif isinstance(raw, str):
        text = raw.strip()
    else:
        raise ValueError(f"Unsupported gold type: {type(raw).__name__}")

    if not text:
        raise ValueError("Empty numeric gold")
    cleaned = text.replace(",", "").strip()
    cleaned = re.sub(r"^([+-]?)\s*(?:\\\$|[$€£])\s*", r"\1", cleaned)
    cleaned = re.sub(r"\s*(?:\\%|%)\s*$", "", cleaned).strip()
    if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", cleaned):
        raise ValueError(f"Invalid numeric gold: {raw!r}")
    if number(cleaned) is None:
        raise ValueError(f"Grader rejected numeric gold: {raw!r}")

    try:
        dec = Decimal(cleaned)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid decimal gold: {raw!r}") from exc
    if dec == 0:
        return "0"
    fixed = format(dec, "f")
    if "." in fixed:
        fixed = fixed.rstrip("0").rstrip(".")
    return fixed


def extract_hash_gold(raw_answer: str) -> str:
    """Extract and canonicalize gold answer appearing after `####`."""
    if not isinstance(raw_answer, str) or "####" not in raw_answer:
        raise ValueError("Missing '####' gold delimiter in answer")
    tail = raw_answer.rsplit("####", 1)[1].strip()
    return canonicalize_numeric_gold(tail)


def normalize_prompt(text: str) -> str:
    """Unicode-NFKC, casefolded, whitespace-collapsed prompt normalization preserving numbers/operators."""
    if not isinstance(text, str):
        raise ValueError("Prompt must be a string")
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def number_masked_skeleton(text: str) -> str:
    """Replace numeric literals in normalized prompt with <NUM> for near-duplicate screening."""
    return _NUM_LITERAL_RE.sub("<NUM>", normalize_prompt(text))


def _token_set(norm_text: str) -> frozenset[str]:
    return frozenset(_TOKEN_RE.findall(norm_text))


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def find_near_duplicates(rows, ref_pools, *, jaccard_threshold: float = 0.85):
    """Find near-duplicate prompt pairs (identical number-masked skeleton or token Jaccard >= threshold).

    Uses exact token-frequency prefix filtering so every pair meeting `jaccard_threshold`
    is found without quadratic brute-force scans.
    """
    candidates = []
    for pool_name, pool_rows in ref_pools.items():
        for r in pool_rows:
            norm = normalize_prompt(r["prompt"])
            candidates.append({
                "pool": pool_name,
                "id": r.get("id", "<unknown>"),
                "skeleton": number_masked_skeleton(norm),
                "tokens": _token_set(norm),
            })

    row_entries = []
    for r in rows:
        norm = normalize_prompt(r["prompt"])
        row_entries.append({
            "pool": "gsm1k",
            "id": r["id"],
            "skeleton": number_masked_skeleton(norm),
            "tokens": _token_set(norm),
        })

    all_entries = row_entries + candidates
    freq = Counter(tok for entry in all_entries for tok in entry["tokens"])

    skel_index = defaultdict(list)
    tok_index = defaultdict(list)
    for idx, entry in enumerate(all_entries):
        skel_index[entry["skeleton"]].append(idx)
        ordered = sorted(entry["tokens"], key=lambda t: (freq[t], t))
        prefix_len = min(len(ordered), int(math.floor((1.0 - jaccard_threshold) * len(ordered))) + 1)
        for tok in ordered[:prefix_len]:
            tok_index[tok].append(idx)

    seen_pairs = set()
    matches = []
    for i, left in enumerate(row_entries):
        cand_indices = set(skel_index[left["skeleton"]])
        for tok in sorted(left["tokens"], key=lambda t: (freq[t], t))[:min(
            len(left["tokens"]), int(math.floor((1.0 - jaccard_threshold) * len(left["tokens"]))) + 1
        )]:
            cand_indices.update(tok_index[tok])

        for j in sorted(cand_indices):
            if j <= i and j < len(row_entries):
                continue
            right = all_entries[j]
            pair_key = (left["id"], right["pool"], right["id"])
            if pair_key in seen_pairs:
                continue
            same_skel = left["skeleton"] == right["skeleton"]
            jac = _jaccard(left["tokens"], right["tokens"])
            if same_skel or jac >= jaccard_threshold:
                seen_pairs.add(pair_key)
                matches.append({
                    "id": left["id"],
                    "matched_pool": right["pool"],
                    "matched_id": right["id"],
                    "same_number_skeleton": same_skel,
                    "token_jaccard": round(jac, 4),
                })
    return matches


def validate_gsm_symbolic_pairs(rows):
    """Ensure every GSM-Symbolic template_id has exactly instances 0 and 1 without duplicates."""
    by_template = defaultdict(list)
    for row in rows:
        if "template_id" not in row or "instance" not in row:
            raise ValueError(f"GSM-Symbolic row {row.get('id')} missing template_id or instance")
        by_template[row["template_id"]].append(row["instance"])
    for tid, instances in sorted(by_template.items()):
        if sorted(instances) != [0, 1]:
            raise ValueError(f"GSM-Symbolic template {tid} has incomplete/duplicate instances {instances}; expected [0, 1]")
    return len(by_template)


def validate_questions(rows):
    """Validate manifest row schema, unique IDs, numeric gold targets, and symbolic pair integrity."""
    if not rows:
        raise ValueError("Question manifest is empty")
    seen_ids = set()
    symbolic_rows = []
    for idx, row in enumerate(rows):
        for key in ("id", "family", "prompt", "answer"):
            if key not in row or row[key] in (None, ""):
                raise ValueError(f"Question row {idx} missing required field {key!r}")
        qid = row["id"]
        if qid in seen_ids:
            raise ValueError(f"Duplicate question id: {qid!r}")
        seen_ids.add(qid)
        if row["family"] in NUMERIC_FAMILIES and number(str(row["answer"])) is None:
            raise ValueError(f"Invalid numeric target for {qid!r}: {row['answer']!r}")
        if row["family"] in CHOICE_FAMILIES:
            ans = str(row["answer"]).strip().upper()
            if len(ans) != 1 or ans not in "ABCDEFGHIJ":
                raise ValueError(f"Invalid choice target for {qid!r}: {row['answer']!r}")
        if row["family"] == "gsm_symbolic" or "template_id" in row or "instance" in row:
            symbolic_rows.append(row)
    if symbolic_rows:
        validate_gsm_symbolic_pairs(symbolic_rows)
    return rows


def download_and_verify(repo_id: str, filename: str, revision: str, expected_sha256: str) -> Path:
    """Download a pinned Hugging Face dataset file and verify SHA-256 before reading."""
    path = Path(hf_hub_download(repo_id, filename, repo_type="dataset", revision=revision))
    actual = file_hash(path)
    if actual != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {repo_id}/{filename}@{revision}: expected {expected_sha256}, got {actual}"
        )
    return path


def load_reference_pools(
    *,
    v6_dir: Path = Path("runs/latent-pilot-v6/data"),
    killtest_dir: Path = Path("runs/v8-grpo-killtest-seed42"),
    sft_dir: Path = Path("runs/v8-sft-pilot-seed42/data"),
    hard_gsm_path: Path = Path("runs/v8b-hard-gsm96.jsonl"),
):
    """Collect Math 400 and adapter train/dev prompt pools for deduplication."""
    math400 = []
    math400_gsm_ids = set()
    for name in ("gsm_test.jsonl", "svamp.jsonl"):
        p = v6_dir / name
        if p.exists():
            items = read_rows(p)
            math400.extend(items)
            if name == "gsm_test.jsonl":
                math400_gsm_ids.update(r["id"] for r in items)

    adapter_train_dev = []
    for seed in (42, 123, 2026):
        if (v6_dir / "bbh.jsonl").exists() and (v6_dir / "ood.jsonl").exists():
            tr, ev = build_splits(v6_dir, seed, 128, False)
            adapter_train_dev.extend({**r, "id": f"grpo-seed{seed}-train:{r['id']}"} for r in tr)
            adapter_train_dev.extend({**r, "id": f"grpo-seed{seed}-eval:{r['id']}"} for r in ev)
    for extra in (
        killtest_dir / "train-split.jsonl",
        killtest_dir / "eval-split.jsonl",
        hard_gsm_path,
    ):
        if extra.exists():
            adapter_train_dev.extend(read_rows(extra))
    for split in ("train", "dev", "calibration", "test"):
        p = sft_dir / f"{split}.jsonl"
        if p.exists():
            adapter_train_dev.extend(read_rows(p))
    for name in ("grpo_train", "grpo_validation", "grpo_probe", "bbh", "ood", "validation", "test"):
        p = v6_dir / f"{name}.jsonl"
        if p.exists():
            adapter_train_dev.extend(read_rows(p))

    distill_pool = []
    distill_path = v6_dir / "distill_candidates.jsonl"
    if distill_path.exists():
        distill_pool = read_rows(distill_path)

    return {
        "math400": math400,
        "math400_gsm_ids": math400_gsm_ids,
        "adapter_train_dev": adapter_train_dev,
        "distill_candidates": distill_pool,
    }


def deduplicate_gsm1k(raw_rows, math400_rows, adapter_rows, *, distill_rows=()):
    """Apply locked exact-dedup rules to raw GSM1k rows and collect near-duplicate report."""
    math400_map = {}
    for r in math400_rows:
        math400_map.setdefault(normalize_prompt(r["prompt"]), r["id"])
    adapter_map = {}
    for r in adapter_rows:
        adapter_map.setdefault(normalize_prompt(r["prompt"]), r["id"])
    distill_map = {}
    for r in distill_rows:
        distill_map.setdefault(normalize_prompt(r["prompt"]), r["id"])

    seen_gsm1k = {}
    kept = []
    removed = []
    distill_matches = []
    for row in raw_rows:
        norm = normalize_prompt(row["prompt"])
        if norm in math400_map:
            removed.append({
                "id": row["id"],
                "source_index": row["source_index"],
                "reason": "overlap_math400",
                "matched_id": math400_map[norm],
            })
            continue
        if norm in adapter_map:
            removed.append({
                "id": row["id"],
                "source_index": row["source_index"],
                "reason": "overlap_adapter_train_dev",
                "matched_id": adapter_map[norm],
            })
            continue
        if norm in seen_gsm1k:
            removed.append({
                "id": row["id"],
                "source_index": row["source_index"],
                "reason": "within_gsm1k",
                "matched_id": seen_gsm1k[norm],
            })
            continue
        seen_gsm1k[norm] = row["id"]
        if norm in distill_map:
            distill_matches.append({"id": row["id"], "matched_id": distill_map[norm]})
        kept.append(row)

    near_dups = find_near_duplicates(
        kept,
        {"math400": math400_rows, "adapter_train_dev": adapter_rows},
        jaccard_threshold=0.85,
    )
    return kept, removed, near_dups, distill_matches


def prepare_gsm1k(arrow_path: Path, out_dir: Path, pools: dict, *, source_sha256: str):
    """Convert pinned GSM1k Arrow IPC stream, deduplicate, and write JSONL + manifest."""
    with arrow_path.open("rb") as stream:
        table = ipc.open_stream(stream).read_all()
    raw_items = table.to_pylist()
    raw_rows = [
        {
            "id": f"gsm1k-test-{idx:04d}",
            "family": "gsm1k",
            "prompt": item["question"],
            "answer": canonicalize_numeric_gold(item["answer"]),
            "source_index": idx,
        }
        for idx, item in enumerate(raw_items)
    ]
    kept, removed, near_dups, distill_matches = deduplicate_gsm1k(
        raw_rows, pools["math400"], pools["adapter_train_dev"], distill_rows=pools["distill_candidates"]
    )
    validate_questions(kept)
    out_jsonl = out_dir / "gsm1k.jsonl"
    write_rows(out_jsonl, kept)
    manifest = {
        "dataset": "gsm1k",
        "source_repo": GSM1K_REPO,
        "source_revision": GSM1K_REV,
        "source_file": GSM1K_FILE,
        "source_sha256": source_sha256,
        "raw_count": len(raw_rows),
        "removed_count": len(removed),
        "remaining_count": len(kept),
        "removed": removed,
        "near_duplicate_count": len(near_dups),
        "near_duplicates": near_dups,
        "distill_candidates_exact_matches": distill_matches,
        "questions_sha256": digest(kept),
        "file_sha256": file_hash(out_jsonl),
    }
    write_json(out_dir / "gsm1k-manifest.json", manifest)
    return kept, manifest


def prepare_gsm_symbolic(jsonl_path: Path, out_dir: Path, pools: dict, *, source_sha256: str):
    """Convert pinned GSM-Symbolic main/test.jsonl (instances 0 and 1), validate pairs, write JSONL + manifest."""
    rows = []
    math400_gsm_ids = pools["math400_gsm_ids"]
    math400_norms = {normalize_prompt(r["prompt"]): r["id"] for r in pools["math400"]}
    adapter_norms = {normalize_prompt(r["prompt"]): r["id"] for r in pools["adapter_train_dev"]}

    with jsonl_path.open(encoding="utf-8") as stream:
        for line in stream:
            raw = json.loads(line)
            inst = int(raw["instance"])
            if inst not in (0, 1):
                continue
            tid = int(raw["id"])
            orig_id = int(raw["original_id"])
            rows.append({
                "id": f"gsm_symbolic-main-t{tid:03d}-i{inst}",
                "family": "gsm_symbolic",
                "prompt": raw["question"],
                "answer": extract_hash_gold(raw["answer"]),
                "template_id": tid,
                "instance": inst,
                "original_id": orig_id,
                "original_in_math400": f"gsm8k-test-{orig_id}" in math400_gsm_ids,
            })

    rows.sort(key=lambda r: (r["template_id"], r["instance"]))
    validate_questions(rows)
    n_templates = validate_gsm_symbolic_pairs(rows)

    flagged_templates = sorted({r["template_id"] for r in rows if r["original_in_math400"]})
    prompt_overlaps = [
        {"id": r["id"], "pool": "math400" if normalize_prompt(r["prompt"]) in math400_norms else "adapter_train_dev"}
        for r in rows
        if normalize_prompt(r["prompt"]) in math400_norms or normalize_prompt(r["prompt"]) in adapter_norms
    ]

    out_jsonl = out_dir / "gsm_symbolic.jsonl"
    write_rows(out_jsonl, rows)
    manifest = {
        "dataset": "gsm_symbolic",
        "subset": "main",
        "instances": [0, 1],
        "source_repo": GSM_SYMBOLIC_REPO,
        "source_revision": GSM_SYMBOLIC_REV,
        "source_file": GSM_SYMBOLIC_FILE,
        "source_sha256": source_sha256,
        "template_count": n_templates,
        "row_count": len(rows),
        "original_in_math400_template_count": len(flagged_templates),
        "original_in_math400_templates": flagged_templates,
        "exact_prompt_overlaps": prompt_overlaps,
        "questions_sha256": digest(rows),
        "file_sha256": file_hash(out_jsonl),
    }
    write_json(out_dir / "gsm_symbolic-manifest.json", manifest)
    return rows, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/v8-eval-datasets"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    gsm1k_src = download_and_verify(GSM1K_REPO, GSM1K_FILE, GSM1K_REV, GSM1K_SHA256)
    sym_src = download_and_verify(GSM_SYMBOLIC_REPO, GSM_SYMBOLIC_FILE, GSM_SYMBOLIC_REV, GSM_SYMBOLIC_SHA256)
    pools = load_reference_pools()

    _, gsm1k_manifest = prepare_gsm1k(gsm1k_src, args.output, pools, source_sha256=GSM1K_SHA256)
    _, sym_manifest = prepare_gsm_symbolic(sym_src, args.output, pools, source_sha256=GSM_SYMBOLIC_SHA256)

    print(
        f"[v8_bench_data] gsm1k: raw={gsm1k_manifest['raw_count']} removed={gsm1k_manifest['removed_count']} "
        f"remaining={gsm1k_manifest['remaining_count']} near_dups={gsm1k_manifest['near_duplicate_count']} "
        f"sha256={gsm1k_manifest['questions_sha256']}",
        flush=True,
    )
    print(
        f"[v8_bench_data] gsm_symbolic: templates={sym_manifest['template_count']} rows={sym_manifest['row_count']} "
        f"orig_in_math400={sym_manifest['original_in_math400_template_count']} "
        f"sha256={sym_manifest['questions_sha256']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
