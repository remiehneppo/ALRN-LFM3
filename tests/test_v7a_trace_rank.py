import unittest

import torch

from alrn.latent.v7a_trace_rank import (
    DEV_MODULI, FIT_MODULI, TEST_MODULI, candidate_scores, cases, centered, fit_axis, measure,
)


class TeacherRankTests(unittest.TestCase):
    def test_splits_hold_out_moduli_and_large_operands(self):
        train = cases(FIT_MODULI, max_operand=10)
        self.assertFalse(set(FIT_MODULI) & (set(DEV_MODULI) | set(TEST_MODULI)))
        self.assertFalse(set(DEV_MODULI) & set(TEST_MODULI))
        self.assertTrue(all(row["operand"] <= 10 and row["start"] + row["operand"] >= row["modulus"]
                            for row in train))
        self.assertTrue(any(row["operand"] > 10 for row in cases(TEST_MODULI)))

    def test_listwise_fit_ignores_padded_candidates_and_per_problem_offset(self):
        features = torch.tensor([[[4.0], [5.0], [99.0]], [[-3.0], [-4.0], [-5.0]]])
        mask = torch.tensor([[True, True, False], [True, True, True]])
        gold = torch.tensor([1, 0])
        inputs = centered(features, mask)
        axis = fit_axis(inputs, mask, gold, 0.01)
        predictions = candidate_scores(inputs, mask, axis)
        self.assertTrue(torch.isneginf(predictions[0, 2]))
        self.assertEqual(measure(predictions, gold)["correct"], 2)
        torch.testing.assert_close(inputs, centered(features + torch.tensor([[[12.0]], [[-21.0]]]), mask))
