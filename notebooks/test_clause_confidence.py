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


class FlagTests(unittest.TestCase):
    def test_renewal_flag_is_dropped_for_model_output_only(self):
        renewal = "This Agreement shall automatically renew for successive one-year terms."
        model = evidence([("m", "Renewal Term", renewal, 0.9, "category_regex"),
                          ("m", "Cap On Liability", CAP_AMOUNT, 0.9, "category_regex")])
        _, flags = CC.score_with_confidence(model, ["m"])
        self.assertEqual(flags.iloc[0]["not_found_flags"], "")
        gold = model.drop(columns=["prob", "method"])
        _, flags = CC.score_with_confidence(gold, ["m"])
        self.assertEqual(flags.iloc[0]["not_found_flags"], R.FLAG_RENEWAL_NO_NOTICE)
        _, flags = CC.score_with_confidence(model.iloc[:1], ["m"])        # the cap flag is kept
        self.assertEqual(flags.iloc[0]["not_found_flags"], R.FLAG_NO_CAP)


class LookNearTests(unittest.TestCase):
    TEXT = ("1. DEFINITIONS\n\nTerms mean things.\n\n12.5 ASSIGNMENT\n\nNeither party may assign. "
            "4. EXCLUSIVITY OF ENDORSEMENT During the term, Consultant shall not endorse others.")

    def test_finds_line_and_inline_headings(self):
        self.assertEqual(CC.heading_before(self.TEXT, self.TEXT.index("Neither")), "12.5 ASSIGNMENT")
        self.assertEqual(CC.heading_before(self.TEXT, self.TEXT.index("Consultant")), "4. EXCLUSIVITY OF ENDORSEMENT")
        self.assertIsNone(CC.heading_before("plain text with no headings at all. " * 5, 100))
        self.assertIsNone(CC.heading_before("1. TERM\n" + "x " * 3000, 6000))       # too far back

    def test_pointer_has_position_and_heading(self):
        text = "1. TERM\n\n" + "word " * 200
        self.assertEqual(CC.look_near(text, len(text) // 2), "near “1. TERM”, about 50% through the contract")
        self.assertEqual(CC.look_near("x" * 100, 25), "about 25% through the contract")

    def test_unconfirmed_clauses_get_their_passage_and_pointer(self):
        text = "12.5 ASSIGNMENT\n\nNeither party may sell its shares. Other words follow here."
        start = text.index("Neither")
        ev = pd.DataFrame({"contract_id": ["t", "t"], "category": ["Anti-Assignment", "Anti-Assignment"],
                           "evidence_text": ["x", "y"], "prob": [0.4, 0.7], "method": [CC.FALLBACK_METHOD] * 2,
                           "start": [0, start], "end": [15, start + 10]})
        clauses, _ = CC.score_with_confidence(ev, ["t"], texts={"t": text})
        row = clauses.iloc[0]
        self.assertEqual((row["passage_start"], row["passage_end"]), (start, start + 10))   # the more probable row
        self.assertTrue(row["look_near"].startswith("near “12.5 ASSIGNMENT”"))
        clauses, _ = CC.score_with_confidence(ev, ["t"])                                    # no texts: no pointer
        self.assertEqual(clauses.iloc[0]["look_near"], "")


class ReportTests(unittest.TestCase):
    def test_report_shows_confidence_and_hides_fallback_text(self):
        ev = evidence([("r", "Audit Rights", AUDIT_ANY_TIME, 0.30, CC.FALLBACK_METHOD),
                       ("r", "Cap On Liability", CAP_AMOUNT, 0.95, "category_regex")])
        clauses, flags = CC.score_with_confidence(ev, ["r"])
        row = C.triage(clauses, flags).set_index("contract_id").loc["r"]
        text = C.render_report("r", row, clauses, set(ev["category"]), "test")
        self.assertIn("| Category | Bucket | Score | Confidence | Why | Evidence |", text)
        low = round(100 * CC.CONFIDENCE_RATES[(False, False)])
        self.assertIn(f"Low ({low}%)<br>model 0.30", text)
        self.assertIn("None found: read the flagged passage.", text)
        self.assertNotIn("at any time", text)
        self.assertIn("- Confidence: High (97%), model 0.95", text)


if __name__ == "__main__":
    unittest.main()
