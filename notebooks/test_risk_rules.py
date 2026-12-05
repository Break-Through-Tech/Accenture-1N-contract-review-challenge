"""Tests for risk_rules.py. Run from the repository root:

    python -m unittest discover -s notebooks -p "test_risk_rules.py"
"""

import unittest
from pathlib import Path

import pandas as pd

import risk_rules as R

REPO_DIR = Path(__file__).resolve().parent.parent

# One short clause per signal that should make it fire. Covers signals that never appear in
# the gold train/tune spans too, so every rule has a checked example.
SIGNAL_EXAMPLES = {
    ("Uncapped Liability", "carve_out_indemnification"): "The cap does not apply to indemnification obligations.",
    ("Uncapped Liability", "carve_out_confidentiality"): "Except for breach of confidentiality obligations, liability is capped.",
    ("Uncapped Liability", "carve_out_ip"): "Except for infringement of intellectual property, liability is capped.",
    ("Uncapped Liability", "carve_out_data"): "Except for a data breach, liability is capped.",
    ("Uncapped Liability", "unlimited_wording"): "Such limitation shall not apply to claims for death.",
    ("Uncapped Liability", "only_narrow_carve_outs"): "Except for fraud or gross negligence, liability is capped.",
    ("Uncapped Liability", "super_cap"): "Data claims are subject to a super cap of three times the fees.",
    ("Change Of Control", "sole_discretion"): "On a change of control, Licensor may terminate in its sole discretion.",
    ("Change Of Control", "indirect_trigger"): "Any direct or indirect acquisition of control is a change of control.",
    ("Change Of Control", "clawback_or_acceleration"): "On a change of control all unpaid fees become immediately due.",
    ("Change Of Control", "reasonable_consent"): "Requires consent, which shall not be unreasonably withheld.",
    ("Change Of Control", "notice_only"): "The Company shall notify Partner promptly after any change of control.",
    ("Change Of Control", "exercise_window"): "Partner may terminate within thirty (30) days after the change of control.",
    ("Anti-Assignment", "operation_of_law_or_merger"): "Neither party may assign, whether by operation of law or otherwise.",
    ("Anti-Assignment", "consent_at_discretion"): "No assignment without consent, which may be withheld in its sole discretion.",
    ("Anti-Assignment", "reasonable_consent"): "No assignment without consent, not to be unreasonably withheld.",
    ("Anti-Assignment", "affiliate_or_successor_exception"): "No assignment without consent, except to an Affiliate.",
    ("Non-Compete", "broad_scope"): "Distributor shall not sell any similar products.",
    ("Non-Compete", "long_duration"): "For a period of three (3) years Distributor shall not compete.",
    ("Non-Compete", "wide_geography"): "Distributor shall not compete anywhere in the world.",
    ("Non-Compete", "survives_termination"): "Distributor shall not compete during the term and after the termination.",
    ("Non-Compete", "short_duration"): "For a period of six (6) months Distributor shall not compete.",
    ("Exclusivity", "requirements_or_sole_source"): "Buyer shall purchase all of its requirements from Supplier.",
    ("Exclusivity", "survives_termination"): "Exclusivity continues for six months following the termination.",
    ("Exclusivity", "mutual"): "The parties agree to a mutually exclusive relationship.",
    ("Exclusivity", "limited_territory"): "Distributor is the exclusive distributor in the Territory.",
    ("Termination For Convenience", "short_notice"): "Customer may terminate for convenience on ten (10) days' notice.",
    ("Termination For Convenience", "mutual"): "Either party may terminate without cause.",
    ("Termination For Convenience", "long_notice"): "Customer may terminate without cause on ninety (90) days prior written notice.",
    ("Termination For Convenience", "termination_fee"): "Customer may terminate without cause by paying the Termination Fee.",
    ("Renewal Term", "automatic_renewal"): "This Agreement shall automatically renew for successive one-year terms.",
    ("Renewal Term", "unilateral_renewal"): "Licensee may, at its option, renew for one more year.",
    ("Renewal Term", "mutual_agreement"): "The term may be renewed upon the mutual agreement of the parties.",
    ("Notice Period To Terminate Renewal", "long_notice"): "unless either party gives notice ninety (90) days prior to the end of the term.",
    ("Notice Period To Terminate Renewal", "short_notice"): "unless either party gives thirty (30) days notice of non-renewal.",
    ("Ip Ownership Assignment", "all_right_title_interest"): "Contractor assigns all right, title and interest in the Work.",
    ("Ip Ownership Assignment", "work_made_for_hire"): "The deliverables are works made for hire.",
    ("Ip Ownership Assignment", "broad_definition"): "Company owns all improvements to the Software.",
    ("Most Favored Nation", "open_ended_comparison"): "Prices shall be no less favorable than those offered to any other customer.",
    ("Most Favored Nation", "defined_comparison"): "Prices no higher than those charged for similar quantities.",
    ("Liquidated Damages", "large_fixed_amount"): "Supplier shall pay $2,000,000 as liquidated damages.",
    ("Liquidated Damages", "any_breach"): "In the event of any breach, Supplier shall pay liquidated damages.",
    ("Liquidated Damages", "punitive_wording"): "A late delivery penalty applies.",
    ("Liquidated Damages", "formula"): "Liquidated damages equal 2% of the monthly fee per day of delay.",
    ("Liquidated Damages", "capped"): "Liquidated damages shall not exceed the order price.",
    ("Liquidated Damages", "reasonable_estimate"): "The amount is a reasonable estimate of loss and not a penalty.",
    ("Insurance", "high_coverage"): "Supplier shall maintain general liability insurance of $5,000,000 per occurrence.",
    ("Insurance", "additional_insured"): "Buyer shall be named as an additional insured.",
    ("Audit Rights", "any_time"): "Licensor may audit the books at any time.",
    ("Audit Rights", "without_notice"): "Inspections may be made without prior notice.",
    ("Audit Rights", "frequency_limit"): "Audits may occur no more than once per calendar year.",
    ("Audit Rights", "notice_required"): "Licensor may audit upon thirty (30) days prior written notice.",
}


def signal(category, name):
    for key in ("riskier", "less_risky"):
        for signal_name, detect, _reason in R.RULES[category][key]:
            if signal_name == name:
                return detect
    raise KeyError((category, name))


class RuleTableTests(unittest.TestCase):
    def test_rules_cover_all_41_model_categories(self):
        thresholds = pd.read_csv(REPO_DIR / "results" / "error_analysis" / "selected_thresholds.csv")
        self.assertEqual(set(thresholds["category"]), R.ALL_CATEGORIES)

    def test_weights_match_risk_factor_table(self):
        expected = {   # rules v2 (docs/rule_recalibration_plan.md)
            "Uncapped Liability": 3, "Change Of Control": 3, "Non-Compete": 3, "Exclusivity": 4,
            "Ip Ownership Assignment": 4, "Termination For Convenience": 2, "Renewal Term": 2,
            "Most Favored Nation": 3, "Liquidated Damages": 3, "Notice Period To Terminate Renewal": 2,
            "Insurance": 2, "Audit Rights": 2, "Anti-Assignment": 2,
        }
        self.assertEqual({c: r["weight"] for c, r in R.RULES.items()}, expected)
        self.assertEqual(set(R.WEIGHTS_V1), set(R.RULES))
        table = (REPO_DIR / "docs" / "risk_factors.md").read_text(encoding="utf-8")
        for category, weight in expected.items():   # the table shows the weights in use
            row = next(l for l in table.splitlines() if l.lower().startswith(f"| **{category.lower()}**")
                       or l.lower().startswith(f"| ↳ **{category.lower()}**"))
            self.assertEqual(row.split("|")[2].strip().split()[0], str(weight), category)

    def test_flag_wording_matches_risk_factor_table(self):
        table = (REPO_DIR / "docs" / "risk_factors.md").read_text(encoding="utf-8")
        self.assertIn(f'"{R.FLAG_NO_CAP}"', table)
        self.assertIn(f'"{R.FLAG_RENEWAL_NO_NOTICE}"', table)

    def test_every_signal_has_an_example_that_fires(self):
        all_signals = {(c, name) for c, rule in R.RULES.items()
                       for key in ("riskier", "less_risky") for name, _d, _r in rule[key]}
        self.assertEqual(all_signals, set(SIGNAL_EXAMPLES))
        for (category, name), text in SIGNAL_EXAMPLES.items():
            with self.subTest(category=category, signal=name):
                self.assertTrue(signal(category, name)(text), text)


class ScoreClauseTests(unittest.TestCase):
    def test_no_signals_scores_base_weight_with_reason(self):
        score, reasons = R.score_clause("Non-Compete", "Distributor shall not compete.")
        weight = R.RULES["Non-Compete"]["weight"]
        self.assertEqual(score, weight)
        self.assertIn(f"base weight {weight}", reasons[0])
        self.assertIn("No riskier or less-risky signals", reasons[1])

    def test_signals_move_score_and_quote_the_text(self):
        score, reasons = R.score_clause(
            "Audit Rights", "Licensor may audit the books at any time without prior notice.")
        self.assertEqual(score, 4)
        self.assertTrue(any(r.startswith("+1: Audit can happen at any time") and "at any time" in r for r in reasons))
        score, _ = R.score_clause("Audit Rights", "Audits no more than once per calendar year upon reasonable notice.")
        self.assertEqual(score, 1)

    def test_adjustment_is_limited_and_score_stays_in_range(self):
        text = ("Distributor shall not sell any similar products anywhere in the world for a period of five (5) years "
                "after the termination.")
        score, reasons = R.score_clause("Non-Compete", text)
        self.assertEqual(score, 5)
        self.assertIn("score limited to 5", reasons[-1])

    def test_risk_buckets_use_configurable_boundaries(self):
        self.assertEqual([R.risk_bucket(score) for score in range(1, 6)],
                         ["Low", "Low", "Medium", "High", "High"])
        self.assertEqual(R.risk_bucket(3, low_max_score=3, medium_max_score=4), "Low")
        self.assertEqual(R.risk_bucket(4, low_max_score=3, medium_max_score=4), "Medium")
        with self.assertRaisesRegex(ValueError, "score must be in 1-5"):
            R.risk_bucket(0)
        with self.assertRaisesRegex(ValueError, "boundaries must satisfy"):
            R.risk_bucket(3, low_max_score=3, medium_max_score=3)

    def test_nearest_tertiles_keep_tied_scores_together(self):
        scores = [1] * 6 + [2] * 3 + [3] * 3 + [4] * 3 + [5] * 3
        cutoffs = R.nearest_tertile_cutoffs(scores)
        self.assertEqual(cutoffs, (1, 3))
        buckets = [R.risk_bucket(score, *cutoffs) for score in scores]
        self.assertEqual([buckets.count(bucket) for bucket in ("Low", "Medium", "High")], [6, 6, 6])
        with self.assertRaisesRegex(ValueError, "at least three distinct scores"):
            R.nearest_tertile_cutoffs([2, 2, 3, 3])

    def test_cap_on_liability_is_flag_only(self):
        score, reasons = R.score_clause("Cap On Liability", "Liability shall not exceed the fees paid in the prior 12 months.")
        self.assertEqual(score, 0)
        self.assertTrue(any(r.startswith("Cap amount or formula found") for r in reasons))

        _, reasons = R.score_clause("Cap On Liability", "Neither party is liable for consequential damages.")
        self.assertTrue(any("Excludes some types of damages" in r and "no maximum amount" in r for r in reasons))

        _, reasons = R.score_clause("Cap On Liability", "Limitation of Liability of the Sponsor.")
        self.assertIn("Cap On Liability present but no amount or formula found — check.", reasons)

        _, reasons = R.score_clause(
            "Cap On Liability",
            "Liability shall not exceed $1,000,000, except for indemnification, confidentiality and fraud. "
            "Service credits count toward this cap.")
        self.assertTrue(any(r.startswith("Many exclusions from the cap") for r in reasons))
        self.assertTrue(any(r.startswith("Mentions service credits") for r in reasons))

    def test_maximum_extent_permitted_by_law_is_not_an_amount(self):
        _, reasons = R.score_clause("Cap On Liability",
                                    "To the maximum extent permitted by law, neither party is liable for lost profits.")
        self.assertFalse(any(r.startswith("Cap amount") for r in reasons))

    def test_merger_exception_is_not_a_merger_restriction(self):
        restriction = "Neither party may assign this Agreement, including by merger, without consent."
        exception = ("Neither party may assign without consent; provided that either party may assign without consent "
                     "in connection with a merger or sale of substantially all of its assets.")
        detect = signal("Anti-Assignment", "operation_of_law_or_merger")
        self.assertTrue(detect(restriction))
        self.assertFalse(detect(exception))
        self.assertTrue(signal("Anti-Assignment", "affiliate_or_successor_exception")(exception))

    def test_operation_of_law_exception_is_not_a_restriction(self):
        detect = signal("Anti-Assignment", "operation_of_law_or_merger")
        self.assertTrue(detect("No party may assign, whether voluntarily or by operation of law, without consent."))
        self.assertFalse(detect("No party may assign (except by operation of law) without consent."))
        self.assertFalse(detect("No party may assign, other than by operation of law, without consent."))

    def test_negated_penalty_wording_is_not_punitive(self):
        punitive = signal("Liquidated Damages", "punitive_wording")
        estimate = signal("Liquidated Damages", "reasonable_estimate")
        for text in ("Such amount shall not be deemed a penalty.", "This is not intended as a penalty.",
                     "It is not to be construed as a penalty.", "The amount is not a penalty."):
            self.assertFalse(punitive(text), text)
            self.assertTrue(estimate(text), text)
        for text in ("A late delivery penalty applies.", "Payment is not excused and a penalty applies."):
            self.assertTrue(punitive(text), text)
            self.assertFalse(estimate(text), text)

    def test_worldwide_license_is_not_non_compete_geography(self):
        self.assertFalse(signal("Non-Compete", "wide_geography")("Licensor grants a worldwide license to the Software."))

    def test_notice_durations_parse_words_digits_and_months(self):
        self.assertEqual(R.notice_days("sixty (60) days prior written notice")[0][0], 60)
        self.assertEqual(R.notice_days("three months' notice")[0][0], 90)
        self.assertEqual(R.notice_days("a term of two (2) years"), [])

    def test_low_probability_adds_a_reason_but_not_a_score_change(self):
        text = "Either party may terminate without cause."
        base, _ = R.score_clause("Termination For Convenience", text)
        score, reasons = R.score_clause("Termination For Convenience", text, prob=0.3)
        self.assertEqual(score, base)
        self.assertIn("confidence is low (0.30)", reasons[-1])
        _, reasons = R.score_clause("Termination For Convenience", text, prob=0.9)
        self.assertNotIn("confidence", reasons[-1])

    def test_bad_inputs_fail_loudly(self):
        with self.assertRaisesRegex(ValueError, "not risk-scored"):
            R.score_clause("Governing Law", "New York law governs.")
        with self.assertRaisesRegex(ValueError, "not a CUAD category"):
            R.score_clause("Made Up", "text")
        with self.assertRaises(AssertionError):
            R.score_clause("Audit Rights", "  ")
        with self.assertRaises(AssertionError):
            R.score_clause("Audit Rights", "Licensor may audit.", prob=1.5)


class ContractTests(unittest.TestCase):
    def test_missing_clause_flags(self):
        self.assertEqual(R.missing_clause_flags(set()), [R.FLAG_NO_CAP])
        self.assertEqual(R.missing_clause_flags({"Cap On Liability", "Renewal Term"}), [R.FLAG_RENEWAL_NO_NOTICE])
        self.assertEqual(R.missing_clause_flags({"Cap On Liability", "Renewal Term",
                                                 "Notice Period To Terminate Renewal"}), [])
        self.assertEqual(R.missing_clause_flags({"Cap On Liability", "Insurance"}), [])

    def test_score_contracts_joins_spans_and_reports_empty_contracts(self):
        evidence = pd.DataFrame([
            {"contract_id": "a", "category": "Cap On Liability", "evidence_text": "Neither party is liable for lost profits."},
            {"contract_id": "a", "category": "Cap On Liability", "evidence_text": "Liability shall not exceed the fees paid."},
            {"contract_id": "a", "category": "Renewal Term", "evidence_text": "This Agreement renews automatically."},
            {"contract_id": "a", "category": "Governing Law", "evidence_text": "Delaware law governs."},
        ])
        clauses, contracts = R.score_contracts(evidence, contract_ids=["a", "b"])
        self.assertEqual(sorted(clauses["category"]), ["Cap On Liability", "Renewal Term"])
        cap = clauses[clauses["category"] == "Cap On Liability"].iloc[0]
        self.assertEqual(cap["n_spans"], 2)
        self.assertTrue(pd.isna(cap["risk_bucket"]))
        self.assertIn("Cap amount or formula found", cap["reasons"])
        renewal = clauses[clauses["category"] == "Renewal Term"].iloc[0]
        expected = R.RULES["Renewal Term"]["weight"] + 1          # "renews automatically" is a riskier signal
        self.assertEqual((renewal["score"], renewal["risk_bucket"]), (expected, R.risk_bucket(expected)))
        a, b = contracts.set_index("contract_id").loc[["a", "b"]].to_dict("records")
        self.assertEqual((a["n_risk_clauses"], a["max_score"], a["top_category"]), (1, expected, "Renewal Term"))
        self.assertEqual(a["not_found_flags"], R.FLAG_RENEWAL_NO_NOTICE)
        self.assertEqual((b["n_risk_clauses"], b["not_found_flags"]), (0, R.FLAG_NO_CAP))


if __name__ == "__main__":
    unittest.main()
