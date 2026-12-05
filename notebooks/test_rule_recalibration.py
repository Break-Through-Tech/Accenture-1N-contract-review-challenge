"""Tests for rule_recalibration.py. Run from the repository root:

    python -m unittest discover -s notebooks -p "test_rule_recalibration.py"
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import risk_rules as R
import risk_validation_set as V
import rule_recalibration as RC

REPO_DIR = Path(__file__).resolve().parent.parent
LLM_DIR = REPO_DIR / "results" / "rule_validation" / "llm_reference"


class SampleTests(unittest.TestCase):
    def test_tune_sheet_is_the_clauses_the_outside_ai_scored(self):
        from risk_validation_set import CUAD_JSON, build_clauses, load_gold_spans, read_ids
        ids = read_ids(R.SPLITS_DIR / "tune_contracts.txt")
        tune = RC.draw_tune(build_clauses(load_gold_spans(CUAD_JSON, ids)))
        ai = pd.read_csv(LLM_DIR / "clauses.csv")
        self.assertEqual(tune["clause_id"].tolist(), ai["id"].tolist())
        self.assertEqual(tune["clause_text"].tolist(), ai["clause_text"].tolist())
        key = pd.read_csv(RC.OUTPUT_DIR / "tune_key.csv")
        self.assertEqual(tune["contract_id"].tolist(), key["contract_id"].tolist())
        originals = tune[tune["repeat_of"].isna()]
        self.assertEqual((len(originals), len(tune) - len(originals)), (72, RC.N_REPEAT))
        self.assertLessEqual(originals["contract_id"].value_counts().max(), RC.MAX_PER_CONTRACT)

    def test_committed_sheets_show_no_rule_output(self):
        for name in RC.SETS:
            sheet = pd.read_csv(RC.ANNOTATION_DIR / name / V.TEMPLATE_FILE, encoding=V.ENCODING)
            self.assertEqual(list(sheet.columns), RC.SHEET_COLUMNS)

    def test_overlap_renumbers_old_clauses(self):
        old = V.read_sample(V.ANNOTATION_DIR)
        overlap = RC.draw_overlap(old)
        self.assertTrue(overlap["category"].value_counts().eq(RC.OVERLAP_PER_CATEGORY).all())
        self.assertTrue(overlap["clause_id"].str.startswith("O").all())
        self.assertTrue(overlap["old_clause_id"].isin(old["clause_id"]).all())


class AgreementTests(unittest.TestCase):
    def _write(self, folder, name, scores, favours="mutual"):
        pd.DataFrame({"id": list(scores), "score": list(scores.values()), "favours": favours,
                      "confidence": "high", "reason": "x"}).to_csv(folder / f"ai_{name}.csv", index=False)

    def test_reads_checks_and_measures_repeats(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ids = ["T1", "T2", "T3"]
            self._write(folder, "a", {"T1": 1, "T2": 4, "T3": 1})
            self._write(folder, "b", {"T1": 2, "T2": 5, "T3": 3})
            self._write(folder, "c", {"T1": 1, "T2": 5, "T3": 1})
            scores = RC.read_answers(folder, ids, known_models=["a", "b", "c"])
            self.assertEqual(list(scores.columns), ["a", "b", "c"])
            repeats = RC.self_consistency(scores, pd.Series([None, None, "T1"], index=ids))
            self.assertEqual(repeats["exact"].to_dict(), {"a": 1.0, "b": 0.0, "c": 1.0})
            with self.assertRaises(AssertionError):                        # not in models.csv
                RC.read_answers(folder, ids, known_models=["a", "b"])
            self._write(folder, "c", {"T1": 1, "T2": 6, "T3": 1})
            with self.assertRaises(AssertionError):
                RC.read_answers(folder, ids)
            self._write(folder, "c", {"T1": 1, "T2": 5, "T3": 1}, favours="ours")
            with self.assertRaises(AssertionError):
                RC.read_answers(folder, ids)


class PromptTests(unittest.TestCase):
    def test_parts_fit_the_paste_limit_and_keep_every_clause_once(self):
        sheet = pd.read_csv(RC.ANNOTATION_DIR / "tune" / V.TEMPLATE_FILE, encoding=V.ENCODING, keep_default_na=False)
        header = (RC.ANNOTATION_DIR / RC.PROMPT_HEADER).read_text(encoding="utf-8")
        examples = RC.render_examples(pd.read_csv(RC.ANNOTATION_DIR / RC.WORKED_EXAMPLES, encoding=V.ENCODING,
                                                  keep_default_na=False))
        parts = RC.build_prompts(sheet, header, examples)
        self.assertGreater(len(parts), 1)
        self.assertTrue(all(len(p) <= RC.MAX_PROMPT_CHARS for p in parts))
        ids = [i for p in parts for i in sheet["clause_id"] if f"\n{i}," in p]
        self.assertEqual(sorted(ids), sorted(sheet["clause_id"]))
        self.assertTrue(all(header.strip() in p and "Worked examples" in p for p in parts))


class RecalibrationTests(unittest.TestCase):
    def test_shrunk_weight_uses_the_old_weight_as_prior(self):
        self.assertEqual(RC.shrunk_weight(6, 2.67, 5), 4)     # (16 + 20) / 10 = 3.6
        self.assertEqual(RC.shrunk_weight(6, 1.0, 5), 3)      # (6 + 20) / 10 = 2.6
        self.assertEqual(RC.shrunk_weight(4, 3.0, 4), 4)      # 3.5 rounds up
        self.assertEqual(RC.shrunk_weight(6, 5.0, 5), 5)

    def test_recalibrate_proposes_without_changing_the_rules(self):
        before = {c: R.RULES[c]["weight"] for c in R.RULES}
        rows = []
        for i in range(6):
            rows.append((f"c{i}", "Uncapped Liability", "Liability shall be unlimited for fraud.", 1))
            rows.append((f"c{i}", "Audit Rights", "Licensor may audit the books at any time without notice.", 3 + i % 2))
        table = pd.DataFrame(rows, columns=["contract_id", "category", "evidence_text", "consensus"])
        out = RC.recalibrate(table, reps=50)
        self.assertEqual({c: R.RULES[c]["weight"] for c in R.RULES}, before)
        self.assertLess(out["weights"]["Uncapped Liability"]["new"], before["Uncapped Liability"])
        self.assertEqual(out["weights"]["Non-Compete"]["new"], before["Non-Compete"])   # no tune clauses: unchanged
        self.assertIn(out["decision"], ("keep the text signals", "drop the text signals"))
        low, high = out["with_minus_weight_only"]["ci95"]
        self.assertTrue(np.isfinite(low) and low <= high)


if __name__ == "__main__":
    unittest.main()
