import unittest

import torch

from alrn.latent.v7a import SlotPilot
from alrn.latent.v7a_generalize import atomic_gate, cases, logits
from test_latent import CFG_V4, tiny_lfm3_model


class GeneralizationTests(unittest.TestCase):
    def test_operand_split_and_template_pairing(self):
        splits = cases((1,), 7217)
        self.assertEqual({name: len(rows) for name, rows in splits.items()},
                         {"train": 77, "validation": 11, "test": 44})
        self.assertEqual({row["template"] for row in splits["train"]}, {"seen"})
        self.assertEqual({row["template"] for row in splits["validation"]}, {"novel"})
        for depth in (1, 2, 3):
            for split, operands in (("train", set(range(1, 8))), ("validation", {8}), ("test", {9, 10})):
                rows = cases((depth,), 7217)[split]
                self.assertEqual({row["start"] for row in rows}, set(range(11)))
                self.assertEqual({value for row in rows for value in row["operands"]}, operands)
                for row in rows:
                    state = row["start"]
                    for operand, target in zip(row["operands"], row["states"], strict=True):
                        state = (state + operand) % 11
                        self.assertEqual(state, target)

    def test_gate_requires_every_seed_and_paired_advantage(self):
        def rows(count):
            return [dict(id=str(i), template="novel", correct=i < count) for i in range(22)]

        cfg = dict(bootstrap_draws=1000, data_seed=7217)
        runs = dict(b3=[rows(0)] * 3, off=[rows(2)] * 3, local=[rows(15)] * 3)
        self.assertTrue(atomic_gate(runs, cfg)["passed"])
        runs["local"][0] = rows(8)
        self.assertFalse(atomic_gate(runs, cfg)["passed"])
        runs["local"] = runs["b3"] = [rows(15)] * 3
        self.assertFalse(atomic_gate(runs, cfg)["passed"])

    def test_one_slot_exposes_base_and_two_ordered_rounds(self):
        model = tiny_lfm3_model()
        cfg = {**CFG_V4, "layers": [0, 2]}
        pilot = SlotPilot(model, cfg, "local", 14, 2)
        ids = torch.tensor([[7, 8, 9, 10, 11]])
        with torch.no_grad():
            full = logits(pilot, ids, 3)
            short = logits(pilot, ids, 3, 1)
            off = logits(pilot, ids, 3, 0)
            final = logits(pilot, ids, 1)
        self.assertEqual([full.shape[1], short.shape[1], off.shape[1]], [3, 2, 1])
        torch.testing.assert_close(final, full[:, -1:])
