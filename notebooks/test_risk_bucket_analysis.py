"""Tests for risk_bucket_analysis.py. Run from the repository root:

    python -m unittest discover -s notebooks -p "test_risk_bucket_analysis.py"
"""

import unittest

import risk_bucket_analysis as A
from risk_validation_set import load_gold_spans


class GoldLoaderTests(unittest.TestCase):
    def test_split_ids_keep_titles_that_end_in_a_space(self):
        ids = A._split_ids("tune")
        self.assertIn("Sonos, Inc. - Manufacturing Agreement ", ids)
        self.assertEqual(len(ids), 66)

    def test_gold_is_the_cleaned_text_the_rules_see(self):
        ids = A._split_ids("tune")[:5]
        gold = A.load_gold(A.TRAIN_DATA, set(ids))
        reference = load_gold_spans(A.TRAIN_DATA, ids)
        self.assertEqual(list(gold.columns), ["contract_id", "category", "evidence_text"])
        self.assertEqual(sorted(gold["evidence_text"]), sorted(reference["evidence_text"]))
        self.assertEqual(set(gold["contract_id"]), set(ids))


if __name__ == "__main__":
    unittest.main()
