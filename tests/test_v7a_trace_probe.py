from collections import Counter
import unittest

import torch

from alrn.latent.v7a_trace_distill import soft_targets
from alrn.latent.v7a_trace_probe import alternatives, direction, schedule, transfer_groups, wrapping


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"] + "<think>"

    def encode(self, text, **kwargs):
        values = [ord(char) for char in text.removesuffix("</think>")]
        return values + [256]


class TraceProbeTests(unittest.TestCase):
    def test_reciprocal_swaps_balance_digits_and_match_positions(self):
        rows = [dict(id=str(i), start=value - 1, operand=1, prompt=f"Case {i}", states=[value])
                for i, value in enumerate((2, 2, 3, 4, 10))]
        options, weights = schedule(Tokenizer(), rows)
        right, wrong = Counter(), Counter()
        for row in rows:
            key, gold = row["id"], row["states"][0]
            right[gold] += sum(weights[key].values())
            wrong.update(weights[key])
            for candidate in weights[key]:
                lhs, rhs = options[key][gold], options[key][candidate]
                self.assertEqual(sum(x != y for x, y in zip(lhs, rhs, strict=True)), 1)
        self.assertEqual(right, wrong)
        self.assertFalse(weights["4"])
        # An activation depending only on the written answer must cancel out.
        vectors = {(row["id"], value): torch.tensor([float(value)])
                   for row in rows for value in options[row["id"]]}
        with self.assertRaisesRegex(ValueError, "Invalid teacher direction"):
            direction(vectors, rows, weights)


    def test_transfer_wrap_filter_and_trace_respect_the_new_modulus(self):
        groups = transfer_groups()
        rows = wrapping(groups["new_modulus_and_operand"])
        self.assertEqual(len(rows), 23)
        self.assertTrue(all(row["states"] == [(row["start"] + row["operand"]) % 13] for row in rows))
        self.assertTrue(all(row["states"][0] in alternatives(Tokenizer(), row) for row in rows))


    def test_soft_targets_remove_per_prompt_score_offsets(self):
        scores = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
        result, scale = soft_targets(scores)
        shifted, shifted_scale = soft_targets(scores + torch.tensor([[20.0], [-31.0]]))
        torch.testing.assert_close(result, shifted)
        torch.testing.assert_close(result.sum(1), torch.ones(2))
        self.assertEqual(scale, shifted_scale)
        self.assertEqual(result.argmax(1).tolist(), [2, 0])
