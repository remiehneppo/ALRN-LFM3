import unittest

import torch
from torch.nn import functional as F

from alrn.latent.v7a_process import CONFIRMATION, clustered, fit_sum_probe, pair_key, split


class ProcessTests(unittest.TestCase):
    def test_confirmation_pairs_are_unseen_even_swapped_or_under_another_modulus(self):
        development, confirmation = split(False), split(True)
        for cohort in (development, confirmation):
            held = {pair_key(row) for group, rows in cohort.items() if group != "train" for row in rows}
            self.assertFalse(held & {pair_key(row) for row in cohort["train"]})
            for row in cohort["train"]:
                self.assertEqual(row["states"], [row["sum"] % row["modulus"]])
        confirm_keys = {pair_key(row) for group, rows in confirmation.items()
                        if group != "train" for row in rows}
        self.assertTrue(confirm_keys.isdisjoint(pair_key(row) for rows in development.values() for row in rows))
        self.assertTrue(set(CONFIRMATION).isdisjoint(row["operand"] for row in confirmation["train"]))

    def test_sum_probe_decodes_known_directions(self):
        train = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
        gold = torch.tensor([7, 8, 9, 10])
        mean, weights = fit_sum_probe(train, gold)
        self.assertTrue(torch.equal((F.normalize(2 * train - mean) @ weights).argmax(1), gold))


    def test_bootstrap_keeps_swapped_operands_in_one_cluster(self):
        rows = [dict(pair=(1, 8), correct=True), dict(pair=(1, 8), correct=False),
                dict(pair=(2, 7), correct=True)]
        self.assertEqual(clustered(rows, "correct"),
                         [{"id": "1:8", "correct": 0.5}, {"id": "2:7", "correct": 1.0}])
