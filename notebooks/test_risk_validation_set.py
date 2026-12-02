"""Tests for risk_validation_set.py. Run from the repository root:

    python -m unittest discover -s notebooks -p "test_risk_validation_set.py"

The annotators here are synthetic and live in a temporary folder. Real annotations are never generated.
"""

import argparse
import json
import math
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import risk_rules as R
import risk_validation_set as V


class AgreementMath(unittest.TestCase):
    def test_cohen_kappa(self):
        self.assertEqual(V.cohen_kappa(["Low", "High", "Medium"], ["Low", "High", "Medium"]), 1.0)
        # observed 0.5; expected 0.5*0.5 + 0.5*0.5 = 0.5 -> kappa 0
        self.assertAlmostEqual(V.cohen_kappa(["Low", "Low", "High", "High"], ["Low", "High", "Low", "High"]), 0.0)
        self.assertTrue(math.isnan(V.cohen_kappa(["Low", "Low"], ["Low", "Low"])))

    def test_fleiss_kappa(self):
        same = pd.DataFrame({"a": ["Low", "High", "Medium"], "b": ["Low", "High", "Medium"], "c": ["Low", "High", "Medium"]})
        self.assertAlmostEqual(V.fleiss_kappa(same), 1.0)
        # worked by hand: P_bar = 0.5, P_e = (3/4)^2 + (1/4)^2 = 0.625 -> kappa = -1/3
        small = pd.DataFrame({"a": ["Low", "Low"], "b": ["Low", "High"]})
        self.assertAlmostEqual(V.fleiss_kappa(small), -1 / 3)

    def test_spearman_constant_is_nan(self):
        self.assertTrue(math.isnan(V.spearman([3, 3, 3], [1, 2, 3])))
        self.assertAlmostEqual(V.spearman([1, 2, 3], [2, 4, 6]), 1.0)

    def test_majority_bucket_and_ties(self):
        self.assertEqual(V.majority_bucket(pd.Series(["High", "High", "Low"])), "High")
        self.assertIsNone(V.majority_bucket(pd.Series(["High", "Low"])))

    def test_consensus_uses_tie_resolutions_only_for_ties(self):
        scores = pd.DataFrame({"a": [5, 1], "b": [4, 3]}, index=["R01", "R02"])
        buckets = pd.DataFrame({"a": ["High", "Low"], "b": ["High", "Medium"]}, index=["R01", "R02"])
        c = V.build_consensus(scores, buckets)
        self.assertEqual(c.loc["R01", "consensus_bucket"], "High")
        self.assertEqual(c.loc["R02", "bucket_source"], "unresolved tie")
        self.assertEqual(c.loc["R01", "consensus_score"], 4.5)
        resolved = V.build_consensus(scores, buckets, pd.DataFrame({"clause_id": ["R02"], "bucket": ["Medium"]}))
        self.assertEqual(resolved.loc["R02", "consensus_bucket"], "Medium")
        self.assertEqual(resolved.loc["R02", "bucket_source"], "team decision")
        with self.assertRaises(AssertionError):   # R01 is not a tie, so it can't be overridden
            V.build_consensus(scores, buckets, pd.DataFrame({"clause_id": ["R01"], "bucket": ["Low"]}))

    def test_rule_bucket(self):
        self.assertIsNone(V.rule_bucket(4, None, None))
        self.assertEqual([V.rule_bucket(s, 3, 4) for s in (1, 2, 3, 4, 5)], ["Low", "Low", "Medium", "High", "High"])


class RealSample(unittest.TestCase):
    """The committed sample comes from validation contracts only and matches a fresh draw."""

    @classmethod
    def setUpClass(cls):
        cls.val_ids = V.read_ids(V.VAL_IDS)
        cls.clauses = V.build_clauses(V.load_gold_spans(V.CUAD_JSON, cls.val_ids))

    def test_sample_is_reproducible_and_valid(self):
        a, b = V.draw_sample(self.clauses), V.draw_sample(self.clauses)
        pd.testing.assert_frame_equal(a, b)
        self.assertTrue(set(a["contract_id"]) <= set(self.val_ids))
        self.assertEqual(set(a["category"]), set(R.RULES))
        self.assertNotIn(R.CAP, set(a["category"]))
        self.assertTrue(50 <= len(a) <= 100, len(a))

    def test_no_test_or_train_contracts(self):
        others = set(V.read_ids(V.REPO_DIR / "data" / "splits" / "train_contracts.txt")) | \
                 set(V.read_ids(V.REPO_DIR / "data" / "splits" / "tune_contracts.txt"))
        test_titles = {d["title"] for d in json.loads((V.REPO_DIR / "data" / "cuad" / "test.json")
                                                     .read_text(encoding="utf-8"))["data"]}
        sample = V.draw_sample(self.clauses)
        self.assertFalse(set(sample["contract_id"]) & (others | test_titles))

    def test_committed_sample_matches_fresh_draw(self):
        path = V.ANNOTATION_DIR / V.SAMPLE_FILE
        if not path.exists():
            self.skipTest("sample not drawn yet")
        pd.testing.assert_frame_equal(V.read_sample(V.ANNOTATION_DIR), V.draw_sample(self.clauses))

    def test_every_sampled_clause_scores(self):
        for c in V.draw_sample(self.clauses).itertuples(index=False):
            score, reasons = R.score_clause(c.category, c.evidence_text)
            self.assertTrue(1 <= score <= 5 and reasons, c.clause_id)


class EndToEnd(unittest.TestCase):
    """analyze on three synthetic annotators in a temp folder."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.sample = pd.DataFrame({
            "clause_id": ["R01", "R02", "R03", "R04"],
            "contract_id": ["c1", "c1", "c2", "c3"],
            "category": ["Audit Rights", "Uncapped Liability", "Insurance", "Anti-Assignment"],
            "evidence_text": ["Licensor may audit the books at any time without prior notice.",
                              "The limitation of liability shall not apply to indemnification obligations.",
                              "Supplier shall maintain general liability insurance.",
                              "Neither party may assign this Agreement without consent, not to be unreasonably withheld."],
        })
        V.write_sample(self.sample, self.dir)

    def tearDown(self):
        self.tmp.cleanup()

    def _annotator(self, name, scores, buckets):
        t = pd.read_csv(self.dir / V.TEMPLATE_FILE, encoding=V.ENCODING, keep_default_na=False)
        t["risk_score"], t["bucket"] = scores, buckets
        t.to_csv(self.dir / f"annotator_{name}.csv", index=False, encoding=V.ENCODING)

    def _args(self, **kw):
        return argparse.Namespace(annotation_dir=self.dir, output_dir=self.dir / "out", min_annotators=3,
                                  medium_from=kw.get("medium_from"), high_from=kw.get("high_from"),
                                  score_gap=V.SCORE_GAP)

    def test_refuses_to_redraw_after_annotation_starts(self):
        self._annotator("a", [3, 5, 1, 1], ["Medium", "High", "Low", "Low"])
        with self.assertRaises(AssertionError):
            V.write_sample(self.sample, self.dir, force=True)

    def test_bad_files_fail_loudly(self):
        self._annotator("a", [3, 5, 1, 9], ["Medium", "High", "Low", "Low"])
        with self.assertRaises(AssertionError):
            V.read_annotation(self.dir / "annotator_a.csv", self.sample["clause_id"])
        self._annotator("a", [3, 5, 1, 2], ["Medium", "High", "Low", "Lowish"])
        with self.assertRaises(AssertionError):
            V.read_annotation(self.dir / "annotator_a.csv", self.sample["clause_id"])
        with self.assertRaises(AssertionError):   # only one annotator file
            V.read_annotations(self.dir, self.sample["clause_id"])

    def test_analyze_writes_every_output(self):
        self._annotator("a", [4, 5, 2, 1], ["High", "High", "Low", "Low"])
        self._annotator("b", [3, 5, 2, 2], ["Medium", "High", "low", "Low"])   # lower-case bucket is accepted
        self._annotator("c", [4, 4, 1, 1], ["High", "High", "Low", "Low"])
        V.cmd_analyze(self._args(medium_from=3, high_from=4))
        out = self.dir / "out"
        for name in ("agreement_summary.json", "pairwise_agreement.csv", "consensus.csv",
                     "rules_on_sample.csv", "disagreements.csv", "category_summary.csv"):
            self.assertTrue((out / name).exists(), name)
        summary = json.loads((out / "agreement_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["n_annotators"], 3)
        self.assertEqual(len(pd.read_csv(out / "pairwise_agreement.csv")), 3)
        table = pd.read_csv(out / "rules_on_sample.csv").set_index("clause_id")
        self.assertEqual(table.loc["R01", "consensus_score"], 4)
        self.assertEqual(table.loc["R01", "rule_score"], R.score_clause("Audit Rights", self.sample.loc[0, "evidence_text"])[0])
        self.assertTrue(table["rule_bucket"].notna().all())

    def test_no_cutoffs_means_no_rule_buckets(self):
        for name in "abc":
            self._annotator(name, [4, 5, 2, 1], ["High", "High", "Low", "Low"])
        V.cmd_analyze(self._args())
        table = pd.read_csv(self.dir / "out" / "rules_on_sample.csv")
        self.assertTrue(table["rule_bucket"].isna().all())
        summary = json.loads((self.dir / "out" / "agreement_summary.json").read_text(encoding="utf-8"))
        self.assertIn("not compared", summary["rule_buckets"])


if __name__ == "__main__":
    unittest.main()
