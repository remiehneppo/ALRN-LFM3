from pathlib import Path
import tempfile
import unittest

from alrn.common import read_json, read_rows
from alrn.latent.v8_data import build_v8_dataset


class TestV8Data(unittest.TestCase):
    def test_disjoint_splits_and_three_distinct_counterfactuals(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "v8-data"
            manifest = build_v8_dataset(
                out,
                split_seed=202612,
                train_size=64,
                calibration_size=16,
                dev_size=32,
                test_size=40,
            )
            self.assertTrue(manifest["disjoint_verified"])
            self.assertEqual(manifest["counts"], {"train": 64, "calibration": 16, "dev": 32, "test": 40})

            all_ids, all_fps = set(), set()
            for split in ("train", "calibration", "dev", "test"):
                rows = read_rows(out / f"{split}.jsonl")
                ids = {r["id"] for r in rows}
                fps = {r["fingerprint"] for r in rows}
                self.assertTrue(all_ids.isdisjoint(ids))
                self.assertTrue(all_fps.isdisjoint(fps))
                all_ids.update(ids)
                all_fps.update(fps)
                for r in rows:
                    self.assertTrue(r["full_trace"])
                    self.assertTrue(r["short_suffix"])
                    self.assertNotEqual(r["full_trace"], r["short_suffix"])

            for split in ("dev", "test"):
                pairs = read_rows(out / f"counterfactual-{split}.jsonl")
                self.assertEqual(len(pairs), manifest["counts"][split])
                for p in pairs:
                    self.assertEqual(len({p["ans_a"], p["ans_b"], p["ans_recomb"]}), 3)
                    self.assertNotEqual(p["mid_a"], p["mid_b"])
            self.assertTrue(read_json(out / "manifest.json")["disjoint_verified"])


if __name__ == "__main__":
    unittest.main()
