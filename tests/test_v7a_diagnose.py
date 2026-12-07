import unittest

from alrn.latent.v7a_diagnose import CONFIRMATION, FOLDS, GROUPS, pick_step, split


class DiagnosticTests(unittest.TestCase):
    def test_confirmation_cases_are_reserved_during_development(self):
        confirm = split(CONFIRMATION, "confirm")

        def keys(rows):
            return {(row["start"], row["operand"]) for row in rows}

        self.assertEqual(keys(confirm["new_operand"]), keys(confirm["new_wording"]))
        reserved = keys(confirm["new_operand"]) | keys(confirm["new_pair"])
        for held in FOLDS:
            fold = split(held, "develop")
            self.assertFalse(reserved & {key for rows in fold.values() for key in keys(rows)})
            self.assertFalse(set(CONFIRMATION) & {row["operand"] for rows in fold.values() for row in rows})

    def test_step_selection_uses_both_folds_and_prefers_earliest_tie(self):
        def record(step, loss):
            return dict(step=step, diagnostics={group: {"loss": loss} for group in GROUPS})

        self.assertEqual(pick_step([[record(50, 3), record(100, 1), record(150, 1)],
                                    [record(50, 1), record(100, 2), record(150, 2)]]), 100)
