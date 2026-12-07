from types import SimpleNamespace
import unittest

import torch

from alrn.latent.v7a_atomic import atomic_splits, batches
from alrn.latent.v7a_continue import evaluate, fit_continuation, operation_features


class ContinuationTests(unittest.TestCase):
    def test_learned_transition_composes_and_uses_supplied_state(self):
        torch.manual_seed(42)
        model, trained = fit_continuation(11, torch.device("cpu"), SimpleNamespace(available=lambda: True))
        self.assertEqual(trained["correct"], 363)
        cases = [
            dict(id="multiply-add", depth=3, states=[4, 9, 1, 4],
                 suffix=operation_features([("*", 5), ("+", 3)], 11, torch.device("cpu"))[None]),
            dict(id="subtract", depth=2, states=[4, 3, 6],
                 suffix=operation_features([("-", 8)], 11, torch.device("cpu"))[None]),
        ]
        for result in evaluate(model, cases):
            self.assertTrue(result["oracle"], result["id"])
            self.assertTrue(result["changed"], result["id"])

        operations = cases[0]["suffix"]
        states = torch.nn.functional.one_hot(torch.tensor([9, 10]), 11).float()
        outputs = model(states, operations.expand(2, -1, -1))
        mixture = model(states.mean(0, keepdim=True), operations)
        torch.testing.assert_close(mixture[0], outputs.mean(0))
        torch.testing.assert_close(mixture.sum(), torch.tensor(1.0))

    def test_atomic_split_holds_out_exact_triples_and_batches_without_padding(self):
        split = atomic_splits(11, 7217)
        self.assertEqual(split, atomic_splits(11, 7217))
        self.assertEqual({name: len(rows) for name, rows in split.items()},
                         {"train": 198, "validation": 66, "test": 66})
        self.assertEqual(len({row for rows in split.values() for row in rows}), 330)
        rows = [([1, 2], 0, "a"), ([1], 1, "b"), ([3, 4], 2, "c")]
        grouped = batches(rows, 2, seed=42)
        self.assertCountEqual([row for group in grouped for row in group], rows)
        self.assertTrue(all(len({len(row[0]) for row in group}) == 1 for group in grouped))
