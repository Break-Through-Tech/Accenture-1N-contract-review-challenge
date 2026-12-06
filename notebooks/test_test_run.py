"""Tests for test_run.py. They never read test.json: the evaluate stage is exercised on validation contracts.

    python -m unittest discover -s notebooks -p "test_test_run.py"
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import risk_validation_set as V
import test_run as T
import triage_pipeline as P


class MetricTests(unittest.TestCase):
    def test_f2_and_warning_metrics(self):
        self.assertAlmostEqual(float(T.fbeta(np.array([2]), np.array([1]), np.array([1]))[0]), 10 / 15)
        out = T.warning_metrics(pd.Series([True, True, False, False]), pd.Series([True, False, True, False]))
        self.assertEqual((out["precision"], out["recall"], out["warnings"]), (0.5, 0.5, 2))


class PredictDryRunTests(unittest.TestCase):
    def test_predict_writes_every_output_once(self):
        ids = P.validation_ids()[:2]
        texts = {cid: P.load_cuad_contract(cid) for cid in ids}
        real = P.run_contract
        saved = lambda raw, cid, mode, **kw: real(raw, cid, "saved")              # stands in for live mode
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with mock.patch.object(T, "OUTPUT_DIR", out), mock.patch.object(T, "test_contracts", lambda: texts), \
                    mock.patch.object(T, "N_TEST", 2), mock.patch.object(T, "commit_hash", lambda: "dry-run"), \
                    mock.patch.object(P, "run_contract", saved):
                T.predict(None)
                with self.assertRaises(AssertionError):
                    T.predict(None)
            for name in ("test_probs.parquet", "contract_queue.csv", "clause_scores.csv", "evidence.csv",
                         "predict_log.csv", "predict_meta.json"):
                self.assertTrue((out / name).exists(), name)
            self.assertEqual(len(pd.read_csv(out / "contract_queue.csv")), 2)


class EvaluateDryRunTests(unittest.TestCase):
    def test_evaluate_runs_end_to_end_on_validation_contracts(self):
        ids = P.validation_ids()[:3]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            probs, queue = [], []
            for cid in ids:          # saved mode stands in for the live predictions
                result = P.run_contract(P.load_cuad_contract(cid), cid, "saved")
                probs.append(result["pred"][["contract_id", "chunk_id", "chunk_start", "chunk_end", "category", "prob"]])
                queue.append(result["contract"].drop(columns="rank"))
            pd.concat(probs).to_parquet(out / "test_probs.parquet", index=False)
            pd.concat(queue).to_csv(out / "contract_queue.csv", index=False)
            (out / "predict_meta.json").write_text('{"commit": "dry-run"}', encoding="utf-8")
            with mock.patch.object(T, "OUTPUT_DIR", out), mock.patch.object(T, "TEST_JSON", V.CUAD_JSON), \
                    mock.patch.object(T, "N_TEST", 3), mock.patch.object(T, "N_BOOTSTRAP", 20), \
                    mock.patch.object(T, "commit_hash", lambda: "dry-run"):
                T.evaluate()
                with self.assertRaises(AssertionError):          # refuses a second run
                    T.evaluate()
            import json
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["contracts"], 3)
            self.assertTrue(0 <= summary["primary_macro_f2_13_risk"]["value"] <= 1)
            self.assertIn("warning_no_cap", summary)
            self.assertEqual(len(pd.read_csv(out / "per_category_risk.csv")), 14)


if __name__ == "__main__":
    unittest.main()
