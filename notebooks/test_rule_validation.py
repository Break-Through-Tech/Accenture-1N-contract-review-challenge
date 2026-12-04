"""Tests for rule_validation.py. Run from the repository root:

    python -m unittest discover -s notebooks -p "test_rule_validation.py"
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import risk_rules as R
import rule_validation as RV

REPO_DIR = Path(__file__).resolve().parent.parent


class HelperTests(unittest.TestCase):
    def test_bucket_from_matches_34_cutoffs_at_zero_shift(self):
        for score in range(1, 6):
            self.assertEqual(RV.bucket_from(score, RV.MEDIUM_FROM, RV.HIGH_FROM), R.risk_bucket(score))
        self.assertEqual(RV.bucket_from(4, 3, 4.4), "Medium")
        with self.assertRaises(AssertionError):
            RV.bucket_from(3, 4, 4)

    def test_agreement_perfect_and_reversed(self):
        scores, buckets = [1, 3, 5], ["Low", "Medium", "High"]
        same = RV.agreement(scores, buckets, scores, buckets)
        self.assertEqual((same["spearman"], same["cohen_kappa"], same["exact_bucket_match"]), (1.0, 1.0, 1.0))
        flipped = RV.agreement(scores, buckets, scores[::-1], buckets[::-1])
        self.assertAlmostEqual(flipped["spearman"], -1.0)
        self.assertAlmostEqual(flipped["mean_abs_score_gap"], 8 / 3)

    def test_model_rule_scores_marks_misses(self):
        sample = pd.DataFrame({"contract_id": ["a", "b"], "category": ["Audit Rights", "Audit Rights"],
                               "evidence_text": ["x", "y"]}, index=pd.Index(["R1", "R2"], name="clause_id"))
        pred = pd.DataFrame({"contract_id": ["a", "a"], "category": ["Audit Rights"] * 2, "start": [50, 10],
                             "evidence_text": ["without prior notice.", "Licensor may audit at any time"]})
        out = RV.model_rule_scores(sample, pred)
        self.assertEqual(out["found"].tolist(), [True, False])
        self.assertEqual(out.loc["R1", "model_rule_score"], 4.0)   # both spans read together, in offset order
        self.assertTrue(np.isnan(out.loc["R2", "model_rule_score"]))


    def test_fallback_sentences_are_not_scored(self):
        sample = pd.DataFrame({"contract_id": ["a", "b"], "category": ["Audit Rights", "Audit Rights"],
                               "evidence_text": ["x", "y"]}, index=pd.Index(["R1", "R2"], name="clause_id"))
        pred = pd.DataFrame({"contract_id": ["a", "a", "b"], "category": ["Audit Rights"] * 3, "start": [10, 50, 5],
                             "evidence_text": ["Licensor may audit the books.", "at any time without prior notice.",
                                               "at any time without prior notice."],
                             "method": ["category_regex", RV.CC.FALLBACK_METHOD, RV.CC.FALLBACK_METHOD]})
        out = RV.model_rule_scores(sample, pred)
        weight = R.RULES["Audit Rights"]["weight"]
        self.assertEqual(out["confirmed"].tolist(), [True, False])
        self.assertEqual(out["model_rule_score"].tolist(), [weight, weight])          # fallback text ignored
        self.assertGreater(out.loc["R2", "model_rule_score_fallback_text"], weight)    # the old way read it


class RunTests(unittest.TestCase):
    def test_run_on_the_committed_validation_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            summary = RV.run(RV.V.ANNOTATION_DIR, RV.PREDICTIONS, out)
            self.assertEqual(summary["n_clauses"], 76)
            found = summary["model"]["clauses_found_by_model"] + summary["model"]["clauses_missed_by_model"]
            self.assertEqual(found, 76)
            for name in ("summary.json", "confusion_gold.csv", "sensitivity.csv", "gold_vs_model.csv",
                         "category_bias.csv"):
                self.assertTrue((out / name).exists(), name)
            confusion = pd.read_csv(out / "confusion_gold.csv", index_col=0)
            self.assertEqual(int(confusion.to_numpy().sum()), 76)
            sens = pd.read_csv(out / "sensitivity.csv")
            base = sens[(sens["medium_shift"] == 0) & (sens["high_shift"] == 0)].iloc[0]
            self.assertTrue(base["same_buckets_as_34"])
            self.assertAlmostEqual(base["kappa_vs_consensus"], summary["rules_vs_consensus_gold"]["cohen_kappa"])


if __name__ == "__main__":
    unittest.main()
