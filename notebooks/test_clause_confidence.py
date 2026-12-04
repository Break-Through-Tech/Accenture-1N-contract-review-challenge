"""Tests for clause_confidence.py. Run from the repository root:

    python -m unittest discover -s notebooks -p "test_clause_confidence.py"
"""

import unittest

import pandas as pd

import clause_confidence as CC
import contract_scoring as C
import risk_rules as R

AUDIT_ANY_TIME = "Licensor may audit the books at any time without prior notice."   # riskier signals fire
AUDIT_PLAIN = "Licensor may audit the books of Distributor."                         # cue, no signal
CAP_AMOUNT = "Liability shall not exceed the fees paid in the prior 12 months."
COLUMNS = ["contract_id", "category", "evidence_text", "prob", "method"]


def evidence(rows):
    return pd.DataFrame(rows, columns=COLUMNS)


class PlaceholderTests(unittest.TestCase):
    def test_placeholder_fires_no_rule_signal(self):
        for category, rule in R.RULES.items():
            self.assertEqual(R.score_clause(category, CC.NO_WORDING)[0], rule["weight"], category)

    def test_rates_match_the_saved_tune_measurement(self):
        saved = pd.read_csv(CC.OUTPUT_DIR / "confidence_rates.csv")
        for r in saved.itertuples(index=False):
            self.assertAlmostEqual(CC.CONFIDENCE_RATES[(bool(r.confirmed), bool(r.prob_high))], r.rate, places=9)
        self.assertEqual(len(saved), len(CC.CONFIDENCE_RATES))
        self.assertIn(CC.UNCONFIRMED_POLICY, CC.POLICIES)


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.ev = evidence([
            ("a", "Audit Rights", AUDIT_ANY_TIME, 0.30, CC.FALLBACK_METHOD),      # unconfirmed, fallback is risky text
            ("b", "Audit Rights", AUDIT_PLAIN, 0.90, "category_regex"),           # confirmed ...
            ("b", "Audit Rights", AUDIT_ANY_TIME, 0.60, CC.FALLBACK_METHOD),      # ... plus a fallback row
            ("b", "Cap On Liability", CAP_AMOUNT, 0.40, CC.FALLBACK_METHOD),      # unconfirmed cap
        ])
        self.clauses, self.flags = CC.score_with_confidence(self.ev, ["a", "b"], "base_weight")
        self.t = self.clauses.set_index(["contract_id", "category"])

    def test_fallback_sentence_is_never_scored_or_shown(self):
        weight = R.RULES["Audit Rights"]["weight"]
        a = self.t.loc[("a", "Audit Rights")]
        self.assertEqual((a["score"], a["confirmed"], a["evidence_text"]), (weight, False, ""))
        self.assertIn("Unconfirmed", a["reasons"])
        b = self.t.loc[("b", "Audit Rights")]
        self.assertTrue(b["confirmed"])
        self.assertEqual(b["score"], weight)                     # the fallback row's signals didn't count
        self.assertNotIn("at any time", b["evidence_text"])

    def test_confidence_comes_from_confirmation_and_probability(self):
        a, b = self.t.loc[("a", "Audit Rights")], self.t.loc[("b", "Audit Rights")]
        self.assertAlmostEqual(a["confidence"], CC.CONFIDENCE_RATES[(False, False)])
        self.assertAlmostEqual(b["confidence"], CC.CONFIDENCE_RATES[(True, True)])    # max prob 0.90
        self.assertEqual((a["confidence_label"], b["confidence_label"]), ("Low", "High"))

    def test_unconfirmed_cap_still_counts_as_found(self):
        flags = self.flags.set_index("contract_id")
        self.assertNotIn(R.FLAG_NO_CAP, flags.loc["b", "not_found_flags"])
        self.assertIn(R.FLAG_NO_CAP, flags.loc["a", "not_found_flags"])
        self.assertIn("no cap wording", self.t.loc[("b", "Cap On Liability"), "reasons"])

    def test_gold_evidence_is_confirmed_with_full_confidence(self):
        gold = pd.DataFrame({"contract_id": ["g"], "category": ["Audit Rights"], "evidence_text": [AUDIT_ANY_TIME]})
        clauses, _ = CC.score_with_confidence(gold, ["g"], "base_weight")
        row = clauses.iloc[0]
        self.assertEqual((row["confirmed"], row["confidence"]), (True, 1.0))
        self.assertEqual(row["score"], R.score_clause("Audit Rights", AUDIT_ANY_TIME)[0])

    def test_policies_set_how_much_unconfirmed_clauses_count(self):
        points = {}
        for policy in CC.POLICIES:
            clauses, flags = CC.score_with_confidence(self.ev, ["a", "b"], policy)
            points[policy] = C.triage(clauses, flags).set_index("contract_id").loc["a", ["risk_points", "n_high"]]
        weight_points = C.clause_points(R.RULES["Audit Rights"]["weight"])
        self.assertEqual(points["base_weight"]["risk_points"], weight_points)
        self.assertEqual(tuple(points["confirmed_only"]), (0, 0))
        self.assertAlmostEqual(points["confidence_weighted"]["risk_points"],
                               weight_points * CC.CONFIDENCE_RATES[(False, False)])
        risky = C.clause_points(R.score_clause("Audit Rights", AUDIT_ANY_TIME)[0])
        self.assertGreater(risky, weight_points)
        self.assertEqual(points["score_fallback_text"]["risk_points"], risky)   # old behaviour read the fallback


class ReportTests(unittest.TestCase):
    def test_report_shows_confidence_and_hides_fallback_text(self):
        ev = evidence([("r", "Audit Rights", AUDIT_ANY_TIME, 0.30, CC.FALLBACK_METHOD),
                       ("r", "Cap On Liability", CAP_AMOUNT, 0.95, "category_regex")])
        clauses, flags = CC.score_with_confidence(ev, ["r"])
        row = C.triage(clauses, flags).set_index("contract_id").loc["r"]
        text = C.render_report("r", row, clauses, set(ev["category"]), "test")
        self.assertIn("| Category | Bucket | Score | Confidence | Why | Evidence |", text)
        self.assertIn("Low (42%)<br>model 0.30", text)
        self.assertIn("None found: read the flagged passage.", text)
        self.assertNotIn("at any time", text)
        self.assertIn("- Confidence: High (97%), model 0.95", text)


if __name__ == "__main__":
    unittest.main()
