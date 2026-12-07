import unittest

import torch

from alrn.latent.v7a_distill import DEVELOPMENT, RESERVED, objective, shared_step, shuffled_ids, trace
from alrn.latent.v7a_diagnose import split
from alrn.latent.v7a import SlotPilot
from test_latent import CFG_V4, tiny_lfm3_model


class DistillationTests(unittest.TestCase):
    def test_trace_and_confirmation_do_not_leak(self):
        confirmation = split(RESERVED, "confirm", reserved=RESERVED, pair_bucket=2)
        reserved = {(row["start"], row["operand"]) for group in ("new_pair", "new_operand")
                    for row in confirmation[group]}
        for held in DEVELOPMENT:
            data = split(held, "develop", reserved=RESERVED, pair_bucket=2)
            self.assertTrue(reserved.isdisjoint((row["start"], row["operand"])
                                               for group in data.values() for row in group))
            self.assertEqual(sum(bool(trace(row)) for row in data["train"]), len(data["train"]))
        with self.assertRaises(ValueError):
            trace(dict(id="bad", start=10, operand=5, states=[5]))

    def test_alignment_updates_slot_without_updating_teacher(self):
        model = tiny_lfm3_model()
        cfg = {**CFG_V4, "layers": [0, 2]}
        head = torch.nn.Linear(model.config.hidden_size, 11)
        pilot = SlotPilot(model, cfg, "local", 14, 2, state_head=head)
        targets = {"x": torch.randn(model.config.hidden_size)}
        objective_loss, components = objective(1.0, targets)(
            pilot, torch.tensor([[7, 8, 9, 10, 11]]), torch.tensor([[3]]), [{"id": "x"}]
        )
        objective_loss.backward()
        self.assertIn("batch_alignment_loss", components)
        self.assertTrue(torch.isfinite(pilot.slot.grad).all())
        self.assertGreater(pilot.slot.grad.abs().sum().item(), 0)
        self.assertIsNone(targets["x"].grad)
        pilot.zero_grad()
        residual_loss, components = objective(1.0, targets, residual=True)(
            pilot, torch.tensor([[7, 8, 9, 10, 11]]), torch.tensor([[3]]), [{"id": "x"}]
        )
        residual_loss.backward()
        self.assertTrue(torch.isfinite(pilot.slot.grad).all())
        self.assertGreater(components["batch_alignment_loss"], 0)
        self.assertEqual(shared_step([[{"step": 25, "selection_score": -1},
                                       {"step": 50, "selection_score": -1}]]), 25)


    def test_shuffle_preserves_targets_without_matching_answer_classes(self):
        rows = [dict(id=str(i), states=[label]) for i, label in enumerate((1, 1, 2, 3, 3))]
        labels = {row["id"]: row["states"] for row in rows}
        donors = shuffled_ids(rows)
        self.assertEqual(donors, shuffled_ids(rows))
        self.assertEqual(set(donors), set(donors.values()))
        self.assertTrue(all(labels[key] != labels[donor] for key, donor in donors.items()))
