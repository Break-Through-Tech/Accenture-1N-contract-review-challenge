"""Tests for contract_level_checks.py. Run from the repository root:

    python -m unittest discover -s notebooks -p "test_contract_level_checks.py"
"""

import unittest

import pandas as pd

import contract_level_checks as K
import risk_rules as R

AUDIT = "Licensor may audit the books at any time without prior notice."
CAP = "Liability shall not exceed the fees paid in the prior 12 months."


class WeightSensitivityTests(unittest.TestCase):
    def test_weight_is_restored_and_kept_in_range(self):
        old = R.RULES["Uncapped Liability"]["weight"]
        with K.weight_moved("Uncapped Liability", +1) as new:
            self.assertEqual(new, min(old + 1, R.MAX_SCORE))
        self.assertEqual(R.RULES["Uncapped Liability"]["weight"], old)
        with self.assertRaises(RuntimeError), K.weight_moved("Audit Rights", -1):
            raise RuntimeError("restored even on error")
        self.assertEqual(R.RULES["Audit Rights"]["weight"], 2)

    def test_sensitivity_counts_priority_changes(self):
        ev = pd.DataFrame([("a", "Audit Rights", AUDIT), ("a", "Cap On Liability", CAP)],
                          columns=["contract_id", "category", "evidence_text"])
        table = K.weight_sensitivity(ev, ["a"])
        self.assertEqual(len(table), 2 * len(R.RULES))
        self.assertTrue(table["contracts_changing_priority"].between(0, 1).all())


class FlagErrorTests(unittest.TestCase):
    def test_false_and_missed_flags(self):
        model = pd.DataFrame({"contract_id": ["x", "y", "z"],
                              "not_found_flags": [R.FLAG_NO_CAP, R.FLAG_NO_CAP, ""]})
        gold = pd.DataFrame({"contract_id": ["x", "y", "z"], "not_found_flags": [R.FLAG_NO_CAP, "", R.FLAG_NO_CAP]})
        out = K.flag_errors(model, gold)[R.FLAG_NO_CAP]
        self.assertEqual((out["model_flags"], out["false_flags_clause_is_in_gold"], out["missed_flags"]), (2, 1, 1))
        self.assertEqual(out["share_of_model_flags_that_are_false"], 0.5)


if __name__ == "__main__":
    unittest.main()
