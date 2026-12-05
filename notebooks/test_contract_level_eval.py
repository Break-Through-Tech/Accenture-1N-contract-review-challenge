"""Tests for contract_level_eval.py. Run from the repository root:

    python -m unittest discover -s notebooks -p "test_contract_level_eval.py"
"""

import unittest

import pandas as pd

import contract_level_eval as E


class ContractAggregationTests(unittest.TestCase):
    def setUp(self):
        self.probs = pd.DataFrame({
            "chunk_id": ["a0", "a1", "b0", "c0"], "contract_id": ["a", "a", "b", "c"],
            "Audit Rights": [0.10, 0.80, 0.30, 0.05], "Insurance": [0.20, 0.10, 0.90, 0.40]})
        self.labels = pd.DataFrame({
            "chunk_id": ["a0", "a1", "b0", "c0"] * 2, "contract_id": ["a", "a", "b", "c"] * 2,
            "category": ["Audit Rights"] * 4 + ["Insurance"] * 4, "label": [0, 1, 0, 0, 0, 0, 1, 1]})
        self.cutoffs = pd.Series({"Audit Rights": 0.5, "Insurance": 0.5})

    def test_contract_score_is_the_max_chunk_and_label_is_any_chunk(self):
        score, labels, flagged = E.to_contracts(self.probs, self.labels, self.cutoffs)
        self.assertEqual(score.loc["a", "Audit Rights"], 0.80)
        self.assertEqual(labels["Audit Rights"].tolist(), [True, False, False])
        self.assertEqual(flagged["Insurance"].tolist(), [False, True, False])     # c's 0.40 is under the cut-off

    def test_per_category_counts_a_contract_once(self):
        table = E.per_category(*E.to_contracts(self.probs, self.labels, self.cutoffs)).set_index("category")
        self.assertEqual(table.loc["Insurance", "positive_contracts"], 2)
        self.assertEqual((table.loc["Insurance", "precision"], table.loc["Insurance", "recall"]), (1.0, 0.5))
        self.assertEqual(table.loc["Audit Rights", "ap"], 1.0)


class DuplicateTests(unittest.TestCase):
    def test_finds_identical_and_skips_unrelated(self):
        texts = pd.Series({"t1": "the supplier shall deliver widgets monthly to the buyer at cost",
                           "t2": "governing law is delaware and venue is wilmington",
                           "v1": "the supplier shall deliver widgets monthly to the buyer at cost",
                           "v2": "an entirely different agreement about software licences and support"})
        dups = E.cross_split_duplicates(texts, ["t1", "t2"], ["v1", "v2"])
        self.assertEqual(dups["contract_id"].tolist(), ["v1"])
        self.assertTrue(dups["identical_text"].iloc[0])


if __name__ == "__main__":
    unittest.main()
