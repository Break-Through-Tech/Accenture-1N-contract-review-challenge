"""Tests for classifier_experiment.py. Run from the repository root:

    python -m unittest discover -s notebooks -p "test_classifier_experiment.py"
"""

import unittest

import numpy as np
from sklearn.metrics import average_precision_score

import classifier_experiment as X


class MetricTests(unittest.TestCase):
    def test_average_precision_matches_sklearn_including_ties(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            y = rng.random(40) < 0.3
            s = rng.integers(0, 6, 40).astype(float)          # many ties
            if y.any():
                self.assertAlmostEqual(X.average_precision(y, s), average_precision_score(y, s))

    def test_macro_f1_counts_each_category(self):
        y = np.array([[1, 0], [0, 1], [1, 1]], bool)
        flags = np.array([[1, 0], [1, 1], [1, 0]], bool)
        self.assertAlmostEqual(X.macro_f1(y, flags, [0, 1]), (0.8 + 2 / 3) / 2)


class CutoffTests(unittest.TestCase):
    def test_best_f1_and_recall_cutoffs(self):
        y = np.array([1, 1, 0, 1, 0, 0], bool)
        s = np.array([0.9, 0.8, 0.7, 0.4, 0.3, 0.1])
        self.assertEqual(X.best_f1_cutoff(y, s), 0.4)            # F1 6/7 at 0.4 beats 0.8 at 0.8
        self.assertEqual(X.recall_cutoff(y, s, 0.8), 0.4)        # needs all 3 positives for recall >= 0.8
        self.assertEqual(X.best_f1_cutoff(np.zeros(3, bool), s[:3]), np.inf)

    def test_folds_partition_the_contracts(self):
        f = X.folds(66)
        self.assertEqual(sorted(np.concatenate(f)), list(range(66)))
        self.assertEqual(len(f), X.N_FOLDS)


class FlaggingTests(unittest.TestCase):
    def test_contract_cutoff_flags_and_chunk_cutoff_picks_evidence(self):
        import pandas as pd
        from evidence_span_extraction import mark_predicted
        cut = pd.DataFrame({"contract": [0.1], "chunk": [0.5]}, index=["Audit Rights"])
        long = pd.DataFrame({"contract_id": ["a", "a", "a", "b", "b"], "chunk_id": list("12345"),
                             "category": "Audit Rights", "prob": [0.6, 0.55, 0.2, 0.3, 0.05]})
        # a: flagged, two chunks above 0.5. b: flagged (0.3 >= 0.1), none above 0.5 -> best chunk only
        self.assertEqual(mark_predicted(long, cut).tolist(), [True, True, False, True, False])
        self.assertFalse(mark_predicted(long.assign(prob=[0.05] * 5), cut).any())     # nothing reaches 0.1


class FBetaTests(unittest.TestCase):
    def test_f2_prefers_recall_and_reduces_to_f1(self):
        import cutoff_round2 as C2
        y = np.array([1, 0, 0, 0, 1, 1], bool)
        s = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
        self.assertEqual(X.best_f1_cutoff(y, s), C2.best_fbeta_cutoff(y, s, 1.0))
        self.assertLessEqual(C2.best_fbeta_cutoff(y, s), X.best_f1_cutoff(y, s))   # F2 never cuts higher
        flags = np.array([[1, 0], [1, 1], [1, 0]], bool)
        truth = np.array([[1, 0], [0, 1], [1, 1]], bool)
        self.assertAlmostEqual(C2.macro_fbeta(truth, flags, [0, 1], 1.0), X.macro_f1(truth, flags, [0, 1]))


if __name__ == "__main__":
    unittest.main()
