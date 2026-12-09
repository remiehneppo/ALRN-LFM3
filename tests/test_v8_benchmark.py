from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from alrn.common import digest, read_json, write_rows
from alrn.latent.scoring import GRADER_VERSION, render_problem, verify_completion
from alrn.latent.v8_bench_analysis import (
    analyze_run,
    compare_with_history,
    mechanism_breakdown,
    paired_bootstrap,
    symbolic_template_summary,
)
from alrn.latent.v8_bench_data import (
    canonicalize_numeric_gold,
    deduplicate_gsm1k,
    extract_hash_gold,
    normalize_prompt,
    validate_gsm_symbolic_pairs,
    validate_questions,
)
from alrn.latent.v8_pilot import PilotJournal, run_paired_blocks


class _DummyTokenizer:
    eos_token = "<|eos|>"
    eos_token_id = 2
    pad_token_id = 0
    chat_template = "dummy"

    def __init__(self):
        self._vocab = {"<think>": 10, "</think>": 11, "<|eos|>": 2}
        self._rev = {10: "<think>", 11: "</think>", 2: "<|eos|>"}

    def convert_tokens_to_ids(self, tok):
        return self._vocab[tok]

    def apply_chat_template(self, messages, *, tokenize=False, enable_thinking=True, add_generation_prompt=True):
        assert enable_thinking is True
        return messages[0]["content"]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self._rev.get(i, "") for i in ids)

    def encode_answer(self, think_len: int, ans_text: str):
        ans_id = 100 + len(self._rev)
        self._rev[ans_id] = ans_text
        return [99] * think_len + [11, ans_id, 2]


class TestBenchDataAndScoring(unittest.TestCase):
    def test_gold_canonicalization_and_hash_extraction(self):
        self.assertEqual(canonicalize_numeric_gold(133), "133")
        self.assertEqual(canonicalize_numeric_gold(-42), "-42")
        self.assertEqual(canonicalize_numeric_gold("-$1,250.50"), "-1250.5")
        self.assertEqual(canonicalize_numeric_gold(3.5), "3.5")
        self.assertEqual(canonicalize_numeric_gold("0.00"), "0")
        self.assertEqual(extract_hash_gold("Step 1\n#### -17.25"), "-17.25")
        with self.assertRaises(ValueError):
            extract_hash_gold("No hash delimiter 42")
        with self.assertRaises(ValueError):
            canonicalize_numeric_gold("abc")

    def test_scoring_gsm1k_and_gsm_symbolic(self):
        tok = _DummyTokenizer()
        for fam, expected in (("gsm1k", "-12"), ("gsm_symbolic", "3.5")):
            row = {"id": f"{fam}-1", "family": fam, "prompt": "Solve 1 + 2.", "answer": expected}
            rendered = render_problem(tok, row)
            self.assertIn("After thinking, give only the final answer.", rendered)
            ids = tok.encode_answer(5, f"#### {expected}")
            res = verify_completion(tok, ids, row, cap=1024)
            self.assertTrue(res["correct"])
            self.assertEqual(res["format_status"], "ok")
        self.assertEqual(GRADER_VERSION, "v8-numeric-choice-v2")

    def test_normalization_and_dedup_rules(self):
        self.assertEqual(normalize_prompt("  What  IS  2 + 3? "), "what is 2 + 3?")
        raw = [
            {"id": "g0", "family": "gsm1k", "prompt": "Math400 overlap 2+2?", "answer": "4", "source_index": 0},
            {"id": "g1", "family": "gsm1k", "prompt": "Train overlap 3*3?", "answer": "9", "source_index": 1},
            {"id": "g2", "family": "gsm1k", "prompt": "Unique Q1: 5+5?", "answer": "10", "source_index": 2},
            {"id": "g3", "family": "gsm1k", "prompt": "  unique   q1: 5+5? ", "answer": "10", "source_index": 3},
        ]
        kept, removed, _, _ = deduplicate_gsm1k(
            raw,
            [{"id": "gsm8k-test-1", "prompt": "math400 overlap 2+2?"}],
            [{"id": "train-1", "prompt": "TRAIN OVERLAP 3*3?"}],
        )
        self.assertEqual([r["id"] for r in kept], ["g2"])
        self.assertEqual(
            [(r["id"], r["reason"]) for r in removed],
            [("g0", "overlap_math400"), ("g1", "overlap_adapter_train_dev"), ("g3", "within_gsm1k")],
        )

    def test_validate_questions_rejects_duplicates_and_incomplete_pairs(self):
        dup = [
            {"id": "x1", "family": "gsm1k", "prompt": "Q1", "answer": "1"},
            {"id": "x1", "family": "gsm1k", "prompt": "Q2", "answer": "2"},
        ]
        with self.assertRaises(ValueError):
            validate_questions(dup)
        bad_pair = [
            {"id": "s0", "family": "gsm_symbolic", "prompt": "Q", "answer": "1", "template_id": 0, "instance": 0},
        ]
        with self.assertRaises(ValueError):
            validate_gsm_symbolic_pairs(bad_pair)
        with self.assertRaises(ValueError):
            validate_questions(bad_pair)


class TestJournalAndResume(unittest.TestCase):
    def test_mid_block_interrupt_and_resume_with_block_alternation(self):
        rows = [
            {"id": f"q{i}", "family": "gsm1k", "prompt": f"What is {i}+{i}?", "answer": str(2 * i)}
            for i in range(6)
        ]
        prov = {"cap": 1024, "questions_sha256": digest(rows), "branches": {"b0": {}, "static": {}}}
        fp = digest(prov)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            call_order = []

            def _run_one(branch, row):
                call_order.append((branch, row["id"]))
                return ({
                    "id": row["id"],
                    "family": row["family"],
                    "correct": True,
                    "answer": row["answer"],
                    "expected": row["answer"],
                    "thinking_tokens": 10,
                    "total_completion_tokens": 12,
                    "format_status": "ok",
                    "stop_reason": "eos",
                    "seconds": 0.1,
                }, f"<think>ok</think>{row['answer']}")

            warmups = []
            j1 = PilotJournal(out / "progress.sqlite", fp, prov)
            _, complete1 = run_paired_blocks(
                rows=rows,
                branches=("b0", "static"),
                journal=j1,
                provenance=prov,
                run_one=_run_one,
                warmup_fn=warmups.append,
                out_dir=out,
                block_size=4,
                stop_after=5,
            )
            j1.close()
            self.assertFalse(complete1)
            self.assertFalse((out / "report.json").exists())
            self.assertEqual(warmups, ["b0", "static"])
            # Block 0 (q0..q3): b0 runs q0..q3, then static runs q0 and stops at 5.
            self.assertEqual(call_order, [("b0", "q0"), ("b0", "q1"), ("b0", "q2"), ("b0", "q3"), ("static", "q0")])

            # Mismatched fingerprint must be rejected.
            with self.assertRaises(ValueError):
                PilotJournal(out / "progress.sqlite", "bad_fingerprint", prov)

            call_order.clear()
            j2 = PilotJournal(out / "progress.sqlite", fp, prov)
            done2, complete2 = run_paired_blocks(
                rows=rows,
                branches=("b0", "static"),
                journal=j2,
                provenance=prov,
                run_one=_run_one,
                warmup_fn=warmups.append,
                out_dir=out,
                block_size=4,
                stop_after=None,
            )
            j2.close()
            self.assertTrue(complete2)
            # Resumes remaining block 0 static (q1..q3), then block 1 alternates to static first then b0.
            self.assertEqual(
                call_order,
                [
                    ("static", "q1"), ("static", "q2"), ("static", "q3"),
                    ("static", "q4"), ("static", "q5"),
                    ("b0", "q4"), ("b0", "q5"),
                ],
            )
            self.assertEqual(len(done2["b0"]), 6)
            self.assertEqual(len(done2["static"]), 6)


class TestBenchmarkAnalysis(unittest.TestCase):
    def _rec(self, qid, fam, correct, tok, sec=1.0, stop="eos", ans="1", **extra):
        return {
            "id": qid,
            "family": fam,
            "correct": correct,
            "answer": ans,
            "expected": "1",
            "thinking_tokens": max(0, tok - 3),
            "total_completion_tokens": tok,
            "format_status": "ok" if stop == "eos" else stop,
            "stop_reason": stop,
            "seconds": sec,
            **extra,
        }

    def test_bootstrap_modes_mechanism_and_history_diff(self):
        b0 = [
            self._rec("t0-i0", "gsm_symbolic", False, 1024, 10.0, stop="token_cap", ans=None, template_id=0, instance=0, original_in_math400=True),
            self._rec("t0-i1", "gsm_symbolic", True, 200, 2.0, ans="1", template_id=0, instance=1, original_in_math400=True),
            self._rec("t1-i0", "gsm_symbolic", True, 200, 2.0, ans="1", template_id=1, instance=0, original_in_math400=False),
            self._rec("t1-i1", "gsm_symbolic", False, 300, 3.0, ans="2", template_id=1, instance=1, original_in_math400=False),
        ]
        st = [
            self._rec("t0-i0", "gsm_symbolic", True, 150, 1.5, ans="1", template_id=0, instance=0, original_in_math400=True),
            self._rec("t0-i1", "gsm_symbolic", True, 150, 1.5, ans="1", template_id=0, instance=1, original_in_math400=True),
            self._rec("t1-i0", "gsm_symbolic", False, 120, 1.2, ans="9", template_id=1, instance=0, original_in_math400=False),
            self._rec("t1-i1", "gsm_symbolic", True, 180, 1.8, ans="1", template_id=1, instance=1, original_in_math400=False),
        ]
        mech = mechanism_breakdown(st, b0)
        self.assertEqual(mech["b0_cap_total"], 1)
        self.assertEqual(mech["b0_cap_rescued_by_static"], 1)
        self.assertEqual(mech["b0_finished_correct_lost_by_static"], 1)
        self.assertEqual(mech["both_finished_diff_answer"], 2)

        boot1 = paired_bootstrap(st, b0, mode="gsm_symbolic", draws=200, seed=42)
        boot2 = paired_bootstrap(st, b0, mode="gsm_symbolic", draws=200, seed=42)
        self.assertEqual(boot1, boot2)
        self.assertEqual(boot1["unit"], "template_cluster")
        self.assertIn("both_instances_correct_delta", boot1)

        sym = symbolic_template_summary(st, b0)
        self.assertEqual(sym["overall"]["static"]["both_correct"], 1)
        self.assertEqual(sym["overall"]["static"]["one_correct"], 1)
        self.assertEqual(sym["original_in_math400_true"]["templates"], 1)

        hist_diff = compare_with_history(st, b0)
        self.assertEqual(hist_diff["any_field_diff_count"], 4)
        self.assertFalse(hist_diff["correct_set_identical"])


if __name__ == "__main__":
    unittest.main()
