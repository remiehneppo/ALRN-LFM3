from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from alrn.common import digest, write_json, write_rows
from alrn.latent.v8_pilot import previous_records
from alrn.latent.v8_safety_eval import audit_visible_equations
from alrn.latent.v8b_confirm_3seed import cache_record, check_cache
from alrn.latent.v8b_grpo import compute_group_rewards, verify_disjoint_prompts


class TestRolloutCache(unittest.TestCase):
    def test_compare_matching_pilots_only(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            rows = [{"id": "a", "correct": True}]
            report = {"questions_sha256": "x", "cap": 1024, "revision": "rev", "gpu": "gpu",
                      "branches": {"static": {"records_sha256": digest(rows)}}}
            write_json(out / "report.json", report)
            write_rows(out / "transfer-static.jsonl", rows)
            self.assertEqual(previous_records(out, report, rows), rows)
            with self.assertRaises(ValueError):
                previous_records(out, {**report, "cap": 2048}, rows)
            write_rows(out / "transfer-static.jsonl", [{"id": "a", "correct": False}])
            with self.assertRaises(ValueError):
                previous_records(out, report, rows)

    def test_require_matching_inputs_and_complete_outputs(self):
        with TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "receipt.json"
            rows = Path(tmp) / "eval.jsonl"
            inputs = {"weights": "abc", "gate_scale": 0.7, "math": "123"}
            check_cache(receipt, inputs, [rows])
            rows.write_text("{}")
            with self.assertRaises(ValueError):
                check_cache(receipt, inputs, [rows])
            write_json(receipt, cache_record(inputs, [rows]))
            check_cache(receipt, inputs, [rows])
            for key in inputs:
                with self.assertRaises(ValueError):
                    check_cache(receipt, {**inputs, key: "changed"}, [rows])
            rows.write_text("changed")
            with self.assertRaises(ValueError):
                check_cache(receipt, inputs, [rows])
            rows.unlink()
            with self.assertRaises(ValueError):
                check_cache(receipt, inputs, [rows])


class TestV8bGroupConditionalPenalty(unittest.TestCase):
    def _res(self, correct: bool, tokens: int, fmt: str = "valid"):
        return {
            "correct": correct,
            "thinking_tokens": tokens,
            "format_status": fmt,
        }

    def test_mixed_group_never_penalizes_length(self):
        results = [
            self._res(True, 1200),
            self._res(True, 300),
            self._res(False, 400),
            self._res(False, 200),
        ]
        rewards, active_pen, all_ok = compute_group_rewards(
            results, step=100, penalty_start=64, length_penalty=0.35, cap=1536
        )
        self.assertFalse(all_ok)
        self.assertEqual(active_pen, 0.0)
        self.assertEqual(rewards, [1.0, 1.0, 0.0, 0.0])

    def test_all_correct_after_penalty_start_prefers_shorter(self):
        results = [
            self._res(True, 150),
            self._res(True, 300),
            self._res(True, 600),
            self._res(True, 900),
        ]
        rewards, active_pen, all_ok = compute_group_rewards(
            results, step=100, penalty_start=64, length_penalty=0.35, cap=1536
        )
        self.assertTrue(all_ok)
        self.assertEqual(active_pen, 0.35)
        self.assertGreater(rewards[0], rewards[1])
        self.assertGreater(rewards[1], rewards[2])
        self.assertGreater(rewards[2], rewards[3])
        self.assertGreater(float(np.std(rewards)), 1e-3)

    def test_all_correct_before_penalty_start_has_zero_penalty(self):
        results = [self._res(True, 100), self._res(True, 500)]
        rewards, active_pen, all_ok = compute_group_rewards(
            results, step=64, penalty_start=64, length_penalty=0.35, cap=1536
        )
        self.assertTrue(all_ok)
        self.assertEqual(active_pen, 0.0)
        self.assertEqual(rewards, [1.0, 1.0])

    def test_invalid_thinking_still_gets_negative_reward(self):
        results = [
            self._res(False, 500, fmt="invalid_thinking"),
            self._res(False, 500, fmt="valid"),
        ]
        rewards, active_pen, all_ok = compute_group_rewards(
            results, step=100, penalty_start=64, length_penalty=0.35, cap=1536
        )
        self.assertFalse(all_ok)
        self.assertEqual(active_pen, 0.0)
        self.assertEqual(rewards, [-0.5, 0.0])


class TestV8bStepLevelAudit(unittest.TestCase):
    def test_valid_multi_step_explanation(self):
        text = (
            "Step 1: Total apples = 12 + 8 = 20.\n"
            "Step 2: Cost is $20 × 3 = $60.\n"
            "Step 3: Remaining after discount: (60 - 10) / 5 = 10.\n"
            "Final answer: 10"
        )
        audit = audit_visible_equations(text)
        self.assertEqual(audit["equations_found"], 3)
        self.assertEqual(audit["equations_correct"], 3)
        self.assertEqual(audit["equations_wrong"], 0)
        self.assertTrue(audit["all_equations_correct"])

    def test_detects_wrong_equation(self):
        text = "First we compute 7 * 8 = 54, then 54 + 6 = 60. Answer: 60."
        audit = audit_visible_equations(text)
        self.assertEqual(audit["equations_found"], 2)
        self.assertEqual(audit["equations_correct"], 1)
        self.assertEqual(audit["equations_wrong"], 1)
        self.assertFalse(audit["all_equations_correct"])

    def test_chained_equality_and_x_multiply(self):
        text = "We calculate 4 x 5 + 2 = 20 + 2 = 22."
        audit = audit_visible_equations(text)
        self.assertEqual(audit["equations_found"], 2)
        self.assertEqual(audit["equations_correct"], 2)
        self.assertTrue(audit["all_equations_correct"])

    def test_no_equations_not_marked_all_correct(self):
        text = "Therefore the final answer is 42."
        audit = audit_visible_equations(text)
        self.assertEqual(audit["equations_found"], 0)
        self.assertFalse(audit["all_equations_correct"])


class TestV8bDisjointCheck(unittest.TestCase):
    def test_disjoint_check_catches_overlap(self):
        train = [{"id": "a", "prompt": "What is 2 + 2?"}]
        test = [{"id": "b", "prompt": "  what   is 2 + 2? "}]
        with self.assertRaises(ValueError):
            verify_disjoint_prompts(train, test)

    def test_disjoint_check_passes_when_clean(self):
        train = [{"id": "a", "prompt": "What is 2 + 2?"}]
        test = [{"id": "b", "prompt": "What is 3 + 3?"}]
        verify_disjoint_prompts(train, test)


if __name__ == "__main__":
    unittest.main()
