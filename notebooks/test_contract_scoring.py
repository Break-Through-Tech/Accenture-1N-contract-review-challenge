"""Tests for contract_scoring.py. Run from the repository root:

    python -m unittest discover -s notebooks -p "test_contract_scoring.py"
"""

import unittest

import pandas as pd

import contract_scoring as C
import risk_rules as R


def evidence(rows):
    return pd.DataFrame(rows, columns=["contract_id", "category", "evidence_text"])


AUDIT_ANY_TIME = "Licensor may audit the books at any time without prior notice."            # 4, High
NON_COMPETE_BROAD = "Distributor shall not sell any similar products anywhere in the world."  # 5, High
UNCAPPED = "The cap does not apply to indemnification obligations."                         # 5, High
IP = "Contractor assigns all right, title and interest in the Work."                         # 5, High
CAP_AMOUNT = "Liability shall not exceed the fees paid in the prior 12 months."
TFC_MUTUAL = "Either party may terminate without cause on ninety (90) days prior written notice."  # 1, Low


class PointsAndPriorityTests(unittest.TestCase):
    def test_clause_points_count_only_what_is_above_low(self):
        self.assertEqual([C.clause_points(s) for s in (1, 2, 3, 4, 5)], [0, 0, 1, 2, 3])
        with self.assertRaises(AssertionError):
            C.clause_points(0)

    def test_priority_levels(self):
        self.assertEqual(C.priority(8, 3, 0)[0], "Review first")
        self.assertEqual(C.priority(7, 3, 0)[0], "Normal")
        self.assertEqual(C.priority(1, 0, 0)[0], "Low")
        self.assertEqual(C.priority(2, 1, 0)[0], "Normal")
        self.assertEqual(C.priority(1, 0, 0)[1], "1 risk points, no High clause and no missing protection.")

    def test_missing_protection_keeps_a_contract_out_of_low(self):
        label, reason = C.priority(0, 0, 1)
        self.assertEqual(label, "Normal")
        self.assertIn("1 missing protection to check", reason)


class TriageTests(unittest.TestCase):
    def setUp(self):
        ev = evidence([
            ("big", "Audit Rights", AUDIT_ANY_TIME), ("big", "Non-Compete", NON_COMPETE_BROAD),
            ("big", "Uncapped Liability", UNCAPPED), ("big", "Ip Ownership Assignment", IP),
            ("big", "Cap On Liability", CAP_AMOUNT),
            ("calm", "Termination For Convenience", TFC_MUTUAL), ("calm", "Cap On Liability", CAP_AMOUNT),
            ("nocap", "Termination For Convenience", TFC_MUTUAL),
        ])
        self.clauses, self.flags = R.score_contracts(ev, ["big", "calm", "nocap", "empty"])
        self.table = C.triage(self.clauses, self.flags).set_index("contract_id")

    def test_points_priorities_and_ranks(self):
        t = self.table
        self.assertEqual(t.loc["big", "risk_points"], 2 + 3 + 3 + 3)
        self.assertEqual((t.loc["big", "priority"], t.loc["big", "rank"], t.loc["big", "n_high"]), ("Review first", 1, 4))
        self.assertEqual(t.loc["calm", "priority"], "Low")
        self.assertEqual(t.loc["nocap", "priority"], "Normal")       # no cap -> "Not found — check"
        self.assertEqual(t.loc["empty", "priority"], "Normal")       # nothing found at all -> no-cap flag too
        self.assertEqual(t.loc["calm", "rank"], 4)                   # Low comes after every Normal
        self.assertEqual(sorted(t["rank"]), [1, 2, 3, 4])

    def test_cap_on_liability_adds_no_points(self):
        self.assertEqual(self.table.loc["calm", "risk_points"], 0)
        self.assertEqual(self.table.loc["calm", "n_risk_clauses"], 1)

    def test_contracts_with_no_clauses_at_all(self):
        clauses, flags = R.score_contracts(evidence([]), ["none"])
        row = C.triage(clauses, flags).iloc[0]
        self.assertEqual((row["risk_points"], row["n_high"], row["n_medium"], row["priority"]), (0, 0, 0, "Normal"))
        text = C.render_report("none", row, clauses, set(), "test")
        self.assertIn("No risk-scored clause types were found.", text)
        self.assertIn(R.FLAG_NO_CAP, text)

    def test_inputs_must_match(self):
        with self.assertRaises(AssertionError):
            C.triage(self.clauses, self.flags[self.flags["contract_id"] != "big"])


class MethodComparisonTests(unittest.TestCase):
    def test_all_methods_reported_and_one_chosen(self):
        ev = evidence([(f"c{i}", cat, text) for i in range(6) for cat, text in
                       [("Audit Rights", AUDIT_ANY_TIME), ("Non-Compete", NON_COMPETE_BROAD),
                        ("Termination For Convenience", TFC_MUTUAL)][: 1 + i % 3]])
        clauses, _ = R.score_contracts(ev)
        out = C.compare_methods(clauses, sorted(ev["contract_id"].unique()), reps=3)
        self.assertEqual(out["method"].tolist(), list(C.METHODS))
        self.assertEqual(out.loc[out["chosen"], "method"].tolist(), [C.CHOSEN_METHOD])
        self.assertTrue(out["tie_probability"].between(0, 1).all())


class ReportTests(unittest.TestCase):
    def test_report_sections_escaping_and_guessed_evidence(self):
        ev = evidence([("a|b", "Audit Rights", AUDIT_ANY_TIME), ("a|b", "Governing Law", "Delaware law governs."),
                       ("a|b", "Cap On Liability", "LIMITATION OF LIABILITY")])
        clauses, flags = R.score_contracts(ev)
        row = C.triage(clauses, flags).set_index("contract_id").loc["a|b"]
        text = C.render_report("a|b", row, clauses, {"Audit Rights", "Governing Law", "Cap On Liability"},
                               "test", guessed_evidence={"Audit Rights"})
        for section in ("## Flagged clauses", "## Liability cap", "## Missing protections", "## Also found"):
            self.assertIn(section, text)
        self.assertIn("a\\|b", text)
        self.assertIn("| Audit Rights | High | 4 |", text)
        self.assertIn("Evidence is a best guess", text)
        self.assertIn("Cap On Liability present but no amount or formula found — check.", text)
        self.assertIn("Governing Law", text.split("## Also found")[1])

    def test_report_without_cap_points_to_missing_protections(self):
        clauses, flags = R.score_contracts(evidence([("x", "Audit Rights", AUDIT_ANY_TIME)]))
        row = C.triage(clauses, flags).set_index("contract_id").loc["x"]
        text = C.render_report("x", row, clauses, {"Audit Rights"}, "test")
        self.assertIn(R.FLAG_NO_CAP, text.split("## Missing protections")[1])
        self.assertNotIn("best guess", text)


if __name__ == "__main__":
    unittest.main()
