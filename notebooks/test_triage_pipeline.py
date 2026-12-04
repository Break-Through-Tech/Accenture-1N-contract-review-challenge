"""Tests for triage_pipeline.py. Run from the repository root:

    python -m unittest discover -s notebooks -p "test_triage_pipeline.py"

They load the ModernBERT tokenizer (downloaded once by Hugging Face) but no model weights: the live path is
tested with a stand-in for predict.predict_contract.
"""

import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import predict
import risk_rules as R
import triage_pipeline as P

REPO_DIR = Path(__file__).resolve().parent.parent
CATEGORIES = sorted(R.ALL_CATEGORIES)


def fake_predict_contract(raw_text, *, contract_id="contract", **_kwargs):
    """Same columns as predict.predict_contract; flags Audit Rights in any chunk that mentions an audit."""
    chunks = predict.chunk_contract(raw_text, contract_id)
    rows = []
    for c in chunks.itertuples(index=False):
        for category in CATEGORIES:
            prob = 0.9 if category == "Audit Rights" and "audit" in c.chunk_text.lower() else 0.01
            rows.append({"contract_id": contract_id, "chunk_id": c.chunk_id, "chunk_index": c.chunk_index,
                         "chunk_start": c.chunk_start, "chunk_end": c.chunk_end, "raw_start": c.raw_start,
                         "raw_end": c.raw_end, "category": category, "prob": prob, "threshold": 0.5,
                         "predicted": prob >= 0.5})
    return pd.DataFrame(rows)


class SavedModeTests(unittest.TestCase):
    def test_matches_saved_evidence_extraction_output(self):
        """Saved mode must reproduce #32's predictions.csv for the same contract, row for row."""
        contract_id = P.validation_ids()[0]
        result = P.run_contract(P.load_cuad_contract(contract_id), contract_id, "saved")
        ours = result["evidence"].assign(chunk_ids=lambda d: d["chunk_ids"].map(";".join))
        ref = pd.read_csv(REPO_DIR / "results" / "evidence_span_extraction" / "regex" / "predictions.csv")
        ref = ref[ref["contract_id"] == contract_id]
        cols = ["category", "start", "end", "method", "chunk_ids", "evidence_text"]
        ours, ref = (d.sort_values(["category", "start"]).reset_index(drop=True) for d in (ours, ref))
        self.assertEqual(ours[cols].values.tolist(), ref[cols].values.tolist())
        np.testing.assert_allclose(ours["prob"], ref["prob"], atol=1e-9)
        self.assertIn("# Contract triage report", result["report"])
        self.assertEqual(len(result["contract"]), 1)

    def test_matches_saved_evidence_detects_differences(self):
        evidence = pd.DataFrame({"category": ["Audit Rights"], "start": [5], "end": [20], "method": ["category_regex"],
                                 "evidence_text": ["audit at any time"], "prob": [0.9], "chunk_ids": [["c__chunk0"]]})
        reference = evidence.assign(chunk_ids="c__chunk0")
        self.assertTrue(P.matches_saved_evidence(evidence, reference))
        self.assertFalse(P.matches_saved_evidence(evidence, reference.assign(prob=0.8)))
        self.assertFalse(P.matches_saved_evidence(evidence, reference.assign(end=21)))
        self.assertFalse(P.matches_saved_evidence(evidence, reference.iloc[:0]))

    def test_saved_mode_refuses_contracts_without_saved_probabilities(self):
        train_id = (REPO_DIR / "data" / "splits" / "train_contracts.txt").read_text().splitlines()[0]
        with self.assertRaisesRegex(AssertionError, "no saved probabilities"):
            P.run_contract(P.load_cuad_contract(train_id), train_id, "saved")


class LiveModeTests(unittest.TestCase):
    TEXT = ("SERVICES AGREEMENT\n\n1. Audit. Licensor may audit the books at any time without prior notice.\n\n"
            "2. Term. This Agreement shall automatically renew for successive one-year terms.\n")

    def test_live_mode_runs_every_stage(self):
        with mock.patch.object(predict, "predict_contract", fake_predict_contract):
            result = P.run_contract(self.TEXT, "toy", "live")
        self.assertEqual(set(result["evidence"]["category"]), {"Audit Rights"})   # one row per matching sentence
        audit = result["clause_scores"].set_index("category").loc["Audit Rights"]
        self.assertEqual((audit["score"], audit["risk_bucket"]), (4.0, "High"))
        self.assertIn(R.FLAG_NO_CAP, result["report"])
        self.assertIn("run live", result["report"])
        self.assertTrue(audit["confirmed"])                       # "audit" is a category cue, so it's confirmed
        self.assertEqual(audit["confidence_label"], "High")

    def test_contract_with_no_positive_predictions(self):
        def nothing(raw_text, **kw):
            return fake_predict_contract(raw_text, **kw).assign(prob=0.01, predicted=False)
        with mock.patch.object(predict, "predict_contract", nothing):
            result = P.run_contract(self.TEXT, "toy", "live")
        self.assertTrue(result["evidence"].empty)
        self.assertEqual(result["contract"].iloc[0]["priority"], "Normal")   # no cap found -> never Low
        self.assertIn("No risk-scored clause types were found.", result["report"])

    def test_missing_category_scores_fail_loudly(self):
        def drop_one(raw_text, **kw):
            pred = fake_predict_contract(raw_text, **kw)
            return pred[pred["category"] != "Parties"]
        with mock.patch.object(predict, "predict_contract", drop_one):
            with self.assertRaisesRegex(AssertionError, "all 41 categories"):
                P.run_contract(self.TEXT, "toy", "live")

    def test_bad_probabilities_fail_loudly(self):
        def broken(raw_text, **kw):
            return fake_predict_contract(raw_text, **kw).assign(prob=1.5)
        with mock.patch.object(predict, "predict_contract", broken):
            with self.assertRaisesRegex(AssertionError, r"outside \[0, 1\]"):
                P.run_contract(self.TEXT, "toy", "live")


if __name__ == "__main__":
    unittest.main()
