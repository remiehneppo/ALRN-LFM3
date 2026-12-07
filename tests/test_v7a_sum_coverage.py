from collections import Counter
import unittest

from alrn.latent.v7a_process import pair_key, split
from alrn.latent.v7a_sum_coverage import datasets


class SumCoverageTests(unittest.TestCase):
    def test_extension_balances_volume_and_covers_only_new_train_labels(self):
        for confirmation in (False, True):
            baseline = split(confirmation)
            variants, missing, extras = datasets(confirmation, 7217)
            original = {row["sum"] for row in baseline["train"]}
            new = {name: {row["sum"] for row in rows["train"]} for name, rows in variants.items()}
            self.assertEqual(new["volume"], original)
            self.assertEqual(new["coverage"] - original, set(missing))
            self.assertEqual(len(extras["coverage"]), len(extras["volume"]))
            signature = lambda rows: Counter((row["modulus"], row["operand"] == 0) for row in rows)
            self.assertEqual(signature(extras["coverage"]), signature(extras["volume"]))
            for variant in variants.values():
                held = {pair_key(row) for group, rows in variant.items() if group != "train" for row in rows}
                self.assertTrue(held.isdisjoint(pair_key(row) for row in variant["train"]))
                self.assertEqual(len({row["id"] for row in variant["train"]}), len(variant["train"]))
            confirmation_pair_keys = {pair_key(row) for name, rows in split(True).items()
                                      if name != "train" for row in rows}
            self.assertTrue(confirmation_pair_keys.isdisjoint(
                pair_key(row) for variant in variants.values() for row in variant["train"]
            ))
