"""Risk rules engine for CUAD clauses (issue #33).

Turns the risk-factor table in ``docs/risk_factors.md`` (#35) into transparent rules:

    score, reasons = score_clause("Audit Rights", evidence_text, prob=0.91)

Every score comes with human-readable reasons. The rules are data (``RULES`` below): each
risk category has the weight from the table plus "riskier when" / "less risky when" text
signals, so they can be tuned without touching the scoring code.

Scoring (constants below):
- start from the category weight (1-5);
- each "riskier" signal found adds 1, each "less risky" signal subtracts 1;
- the net adjustment is limited to +/-2 and the final score is kept within 1-5.

Cap On Liability has no weight (a cap is protective). It gets score 0 and flags only.
Missing clauses are never scored, only flagged ("Not found - check"), as the table says.

The model probability is not part of the risk score (risk and confidence are different
things), but a low probability adds a reason asking the reviewer to confirm the clause.

Run from the repository root to score gold CUAD clauses and save sample outputs:

    python notebooks/risk_rules.py
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

REPO_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_DIR / "data" / "processed"
SPLITS_DIR = REPO_DIR / "data" / "splits"
OUTPUT_DIR = REPO_DIR / "results" / "risk_rules"

MIN_SCORE, MAX_SCORE = 1, 5
LOW_MAX_SCORE = 2
MEDIUM_MAX_SCORE = 3
SIGNAL_STEP = 1          # added or subtracted per signal found
MAX_ADJUSTMENT = 2       # limit on the net adjustment from signals
LOW_CONFIDENCE = 0.5     # below this, ask the reviewer to confirm the clause exists
SNIPPET_CHARS = 70
JOINER = " … "           # joins several evidence spans of the same category

FLAG_NO_CAP = "No limitation of liability found — check."
FLAG_RENEWAL_NO_NOTICE = "Renewal found but no notice period — check how renewal is stopped."

# --------------------------------------------------------------------------- text helpers

NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "eighteen": 18,
    "twenty": 20, "thirty": 30, "forty": 40, "forty-five": 45, "sixty": 60, "seventy-five": 75,
    "ninety": 90, "one hundred twenty": 120, "one hundred and twenty": 120,
    "one hundred eighty": 180, "one hundred and eighty": 180,
}
_NUMBER = r"(\d+|" + "|".join(sorted(map(re.escape, NUMBER_WORDS), key=len, reverse=True)) + r")"
# "sixty (60) days", "60 days", "sixty days", "3 months", "two (2) years"
DURATION = re.compile(
    _NUMBER + r"(?:\s*\(\s*(\d+)\s*\))?[\s-]*(?:calendar\s+|business\s+|consecutive\s+)?"
    r"(day|month|year)s?\b", re.IGNORECASE)
UNIT_DAYS = {"day": 1, "month": 30, "year": 365}
MONEY = re.compile(
    r"(?:US\s?\$|\$|USD\s?|U\.S\.\s?\$)\s?(\d[\d,]*(?:\.\d+)?)\s*(million|billion)?", re.IGNORECASE)


def _to_int(word: str) -> int:
    return int(word) if word.isdigit() else NUMBER_WORDS[word.lower()]


def _duration_matches(text: str):
    for m in DURATION.finditer(text):
        value = int(m.group(2)) if m.group(2) else _to_int(m.group(1))
        yield value * UNIT_DAYS[m.group(3).lower()], m


def durations(text: str) -> list[tuple[int, str]]:
    """All durations in ``text`` as (days, matched text). Uses the digits in "(60)" if given."""
    return [(days, m.group(0)) for days, m in _duration_matches(text)]


def notice_days(text: str) -> list[tuple[int, str]]:
    """Durations of up to a year followed closely by notice wording ("60 days' prior written notice")."""
    return [(days, m.group(0)) for days, m in _duration_matches(text)
            if days <= 365 and re.search(r"\b(?:prior|before|advance|notice)\b", text[m.end():m.end() + 40], re.IGNORECASE)]


def money_amounts(text: str) -> list[tuple[float, str]]:
    found = []
    for m in MONEY.finditer(text):
        value = float(m.group(1).replace(",", ""))
        scale = {"million": 1e6, "billion": 1e9}.get((m.group(2) or "").lower(), 1)
        found.append((value * scale, m.group(0).strip()))
    return found


def _snippet(text: str, start: int, end: int) -> str:
    pad = max(0, (SNIPPET_CHARS - (end - start)) // 2)
    left, right = max(0, start - pad), min(len(text), end + pad)
    piece = " ".join(text[left:right].split())
    return ("…" if left else "") + piece + ("…" if right < len(text) else "")


def _regex(pattern: str):
    """Detector that returns a snippet around the first match of ``pattern`` (case-insensitive)."""
    compiled = re.compile(pattern, re.IGNORECASE)

    def detect(text: str) -> str | None:
        m = compiled.search(text)
        return _snippet(text, m.start(), m.end()) if m else None
    detect.pattern = pattern
    return detect


def _all_of(*patterns: str):
    """Detector that fires only when every pattern matches; quotes the first one."""
    detectors = [_regex(p) for p in patterns]

    def detect(text: str) -> str | None:
        hits = [d(text) for d in detectors]
        return hits[0] if all(hits) else None
    return detect


def _without(pattern: str, *excluded: str):
    """Detector for ``pattern`` that does not fire when any ``excluded`` pattern also matches."""
    main, blockers = _regex(pattern), [re.compile(p, re.IGNORECASE) for p in excluded]

    def detect(text: str) -> str | None:
        return None if any(b.search(text) for b in blockers) else main(text)
    return detect


# --------------------------------------------------------------------------- detectors needing logic

BROAD_CARVE_OUTS = {
    "indemnification": r"\bindemnif",
    "confidentiality": r"\bconfidential",
    "IP infringement": r"\binfring|\bintellectual property|\bproprietary rights",
    "data breach": r"\bdata (?:breach|security|protection)|\bprivacy\b|\bpersonal (?:data|information)",
}
# "not a penalty", "shall not be deemed a penalty", "is not intended as a penalty", "not to be construed as a penalty"
NOT_A_PENALTY = r"\bnot\b(?:\s+(?!and\b|or\b|but\b)\w+){0,3}?\s+(?:as\s+)?an?\s+penalty\b"   # never across and/or/but
NARROW_CARVE_OUTS = r"\bfraud|\bgross(?:ly)? negligen|\bwil(?:l)?ful (?:misconduct|breach)|\bintentional misconduct"


def _broad_carve_out(name: str):
    return _regex(BROAD_CARVE_OUTS[name])


def _only_narrow_carve_outs(text: str) -> str | None:
    if any(re.search(p, text, re.IGNORECASE) for p in BROAD_CARVE_OUTS.values()):
        return None
    return _regex(NARROW_CARVE_OUTS)(text)


def _long_notice(text: str) -> str | None:
    long_ = [(d, m) for d, m in notice_days(text) if d >= 90]
    return f"{long_[0][1]} notice" if long_ else None


def _short_notice(text: str) -> str | None:
    found = notice_days(text)
    if found and max(d for d, _ in found) <= 30:
        return f"{found[0][1]} notice"
    return None


def restriction_durations(text: str) -> list[tuple[int, str]]:
    """Durations that read as how long a restriction lasts ("for a period of two years",
    "twelve (12) months after termination"), not unrelated numbers in the same clause."""
    found = []
    for days, m in _duration_matches(text):
        before = text[max(0, m.start() - 30):m.start()]
        after = text[m.end():m.end() + 40]
        if re.search(r"\b(?:period of|for|during|term of)\s*(?:a |an |the )?$", before, re.IGNORECASE) or \
                re.search(r"^\W*(?:immediately )?(?:after|following|from|thereafter|post)\b", after, re.IGNORECASE):
            found.append((days, m.group(0)))
    return found


def _long_duration(text: str) -> str | None:
    long_ = [(d, m) for d, m in restriction_durations(text) if d >= 2 * 365]
    return long_[0][1] if long_ else None


def _short_duration(text: str) -> str | None:
    found = restriction_durations(text)
    if found and max(d for d, _ in found) <= 365:
        return found[0][1]
    return None


def _money_at_least(threshold: float):
    def detect(text: str) -> str | None:
        big = [m for v, m in money_amounts(text) if v >= threshold]
        return big[0] if big else None
    return detect


# A merger or sale of the business named after "except / provided / notwithstanding" is an exception
# (the buyer may take over the contract), not a restriction.
MERGER_EXCEPTION = (r"\b(?:except|provided|however|notwithstanding)\b[^.;]{0,300}?\b(?:merger|acquisition|acquires|acquiror|"
                    r"acquirer|sale of all|substantially all)|\b(?:consent|approval)\b[^.;]{0,40}\bnot (?:be )?required\b"
                    r"[^.;]{0,120}\b(?:merger|acquisition|substantially all)|\bsuccessor\w*\b[^.;]{0,120}\bby (?:way of )?"
                    r"(?:merger|acquisition)|\b(?:merger|acquisition)\b[^.;]{0,60}\b(?:does|shall|will) not require\b")
# "except by operation of law" / "other than by operation of law" is an exception, not a restriction.
_OPERATION_OF_LAW = _regex(r"(?<!except )(?<!other than )(?<!excluding )\bby operation of law\b")
_MERGER_COVERED = _without(r"\b(?:by|through|including) (?:way of )?(?:a )?merger\b|"
                           r"\b(?:merger|change (?:of|in) control)\b.{0,80}\bdeemed (?:to be )?(?:an? )?(?:assignment|transfer)",
                           MERGER_EXCEPTION)


def _operation_of_law_or_merger(text: str) -> str | None:
    return _OPERATION_OF_LAW(text) or _MERGER_COVERED(text)


# --------------------------------------------------------------------------- the rules (data)
# Weights are rules v2 (2026-12-05): set by notebooks/rule_recalibration.py ``apply`` from the median of three
# AI models scoring 72 tune clauses blind, shrunk toward the v1 weight (k = 4; docs/rule_recalibration_plan.md).
# Five weights moved down; signals are unchanged. WEIGHTS_V1 keeps the original weights for comparison.

WEIGHTS_V1 = {
    "Uncapped Liability": 5, "Change Of Control": 4, "Non-Compete": 4, "Exclusivity": 4,
    "Ip Ownership Assignment": 4, "Termination For Convenience": 3, "Renewal Term": 3,
    "Most Favored Nation": 3, "Liquidated Damages": 3, "Notice Period To Terminate Renewal": 2,
    "Insurance": 2, "Audit Rights": 2, "Anti-Assignment": 2,
}
# Each signal is (name, detector, reason). A detector takes the evidence text and returns a
# short quote of what it found, or None. Names are stable ids for tuning and reporting.

RULES = {
    "Uncapped Liability": {
        "weight": 3, "sources": "S1, S3",
        "riskier": [
            ("carve_out_indemnification", _broad_carve_out("indemnification"),
             "Liability for indemnification is carved out of the cap"),
            ("carve_out_confidentiality", _broad_carve_out("confidentiality"),
             "Liability for confidentiality breaches is carved out of the cap"),
            ("carve_out_ip", _broad_carve_out("IP infringement"),
             "Liability for IP infringement is carved out of the cap"),
            ("carve_out_data", _broad_carve_out("data breach"),
             "Liability for data breaches is carved out of the cap"),
            ("unlimited_wording", _regex(r"\bunlimited\b|\bshall not apply to\b|\bshall not limit\b"),
             "Says the limit does not apply or liability is unlimited"),
        ],
        "less_risky": [
            ("only_narrow_carve_outs", _only_narrow_carve_outs,
             "Carve-outs limited to fraud, gross negligence or wilful misconduct"),
            ("super_cap", _regex(r"\bsuper[- ]?cap\b"), "Uses a higher \"super cap\" instead of no cap"),
        ],
    },
    "Change Of Control": {
        "weight": 3, "sources": "S1, S7, S8",
        "riskier": [
            ("sole_discretion", _regex(r"\b(?:sole|absolute) discretion\b|\badverse to (?:its|their|the) interests?\b"),
             "Counterparty may act at its sole discretion"),
            ("indirect_trigger", _regex(r"\bindirect(?:ly)?\b"),
             "Indirect ownership changes also trigger it"),
            ("clawback_or_acceleration", _regex(r"\bclaw[- ]?back\b|\baccelerat|\bimmediately (?:due|payable)\b"),
             "Clawback or accelerated payment on change of control"),
        ],
        "less_risky": [
            ("reasonable_consent", _regex(r"\bnot (?:to )?be unreasonably withheld\b"),
             "Consent not to be unreasonably withheld"),
            ("notice_only", _without(r"\bnotif(?:y|ication)\b|\b(?:written )?notice\b", r"\bterminat", r"\bconsent\b", r"\bapprov"),
             "Only requires notice of the change"),
            ("exercise_window", _regex(r"\bwithin (?:\w+ )?\(?\d*\)? ?(?:days|months)\b.{0,80}\b(?:change|terminat)|"
                                       r"\bterminat\w*.{0,80}\bwithin (?:\w+ )?\(?\d*\)? ?(?:days|months)\b"),
             "Right must be exercised within a fixed window"),
        ],
    },
    "Anti-Assignment": {
        "weight": 2, "sources": "S1, S6, S7, S8",
        "riskier": [
            ("operation_of_law_or_merger", _operation_of_law_or_merger,
             "Also covers transfers by operation of law or by merger"),
            ("consent_at_discretion", _regex(r"\b(?:sole|absolute) (?:and absolute )?discretion\b"),
             "Consent is at the counterparty's discretion"),
        ],
        "less_risky": [
            ("reasonable_consent", _regex(r"\bnot (?:to )?be unreasonably (?:withheld|delayed|conditioned)\b"),
             "Consent not to be unreasonably withheld"),
            ("affiliate_or_successor_exception",
             _regex(r"\b(?:except|provided|however|notwithstanding|without (?:such )?consent)\b.{0,120}\b(?:affiliate|successor)|"
                    r"\b(?:affiliate|successor)s?\b.{0,80}\bwithout (?:the )?(?:prior )?(?:written )?consent\b|" + MERGER_EXCEPTION),
             "Exception for affiliates or successors (including a buyer in a merger or sale)"),
        ],
    },
    "Non-Compete": {
        "weight": 3, "sources": "S1, S10",
        "riskier": [
            ("broad_scope", _regex(r"\b(?:any|all) (?:business|products?|services?|activit\w*)\b.{0,60}\b(?:compet|similar)|"
                                   r"\b(?:similar|competing|competitive) (?:business|products?|services?)\b"),
             "Broad scope (any competing or similar business)"),
            ("long_duration", _long_duration, "Long duration (2 years or more)"),
            ("wide_geography", _regex(r"\bworld[- ]?wide\b(?!.{0,40}\b(?:licen[cs]e|sales|marketing|rights?)\b)|\banywhere in the world\b|"
                   r"\bthroughout the world\b|\bin any (?:country|jurisdiction|geographic)"),
             "Wide or worldwide geography"),
            ("survives_termination", _regex(r"\b(?:after|following|beyond|subsequent to) (?:the )?(?:termination|expiration|expiry)\b|"
                                            r"\bsurviv"),
             "Continues after the contract ends"),
        ],
        "less_risky": [
            ("short_duration", _short_duration, "Short duration (1 year or less)"),
        ],
    },
    "Exclusivity": {
        "weight": 4, "sources": "S1, S4",
        "riskier": [
            ("requirements_or_sole_source", _regex(r"\ball (?:of )?(?:its|their|the) (?:\w+ )?requirements\b|"
                                                   r"\bsole (?:and exclusive )?(?:source|supplier|provider|distributor)\b"),
             "Covers all requirements or makes one party the sole source"),
            ("survives_termination", _regex(r"\b(?:after|following) (?:the )?(?:termination|expiration|expiry)\b|\bsurviv"),
             "Continues after the contract ends"),
        ],
        "less_risky": [
            ("mutual", _regex(r"\bmutual(?:ly)? exclusiv|\breciprocal(?:ly)?\b|\bneither party (?:shall|will|may)\b"),
             "Mutual commitment"),
            ("limited_territory", _without(r"\b(?:in|within|throughout) the territory\b", r"\bworld[- ]?wide\b"),
             "Limited to a defined territory"),
        ],
    },
    "Termination For Convenience": {
        "weight": 2, "sources": "S1, S3, S5",
        "riskier": [
            ("short_notice", _short_notice, "Short notice (30 days or less)"),
        ],
        "less_risky": [
            ("mutual", _regex(r"\b(?:either|each|both) part(?:y|ies)\b"), "Both parties have the right"),
            ("long_notice", _long_notice, "Long notice (90 days or more)"),
            ("termination_fee", _regex(r"\btermination (?:fee|charge|payment)\b|\bearly termination fee\b|\bbreak fee\b"),
             "A termination fee is payable"),
        ],
    },
    "Renewal Term": {
        "weight": 2, "sources": "S1, S3, S4",
        "riskier": [
            ("automatic_renewal", _regex(r"\bautomatic(?:ally)?\b.{0,40}\b(?:renew|extend)|\b(?:renew|extend)\w*\b.{0,40}\bautomatic|"
                                         r"\bsuccessive\b|\btacit(?:ly)?\b|\bevergreen\b"),
             "Renews automatically for further terms"),
            ("unilateral_renewal", _regex(r"\bat (?:its|their|\w+'s) (?:sole )?option\b|\bsole option\b|\bright to (?:renew|extend)\b"),
             "Only one party holds the renewal right"),
        ],
        "less_risky": [
            ("mutual_agreement", _regex(r"\bmutual(?:ly)? (?:written )?agree|\bby mutual\b|\bagreed (?:to )?in writing by both|"
                                        r"\bupon (?:the )?(?:written )?agreement of (?:both|the) parties\b"),
             "Renewal requires both parties' agreement"),
        ],
    },
    "Notice Period To Terminate Renewal": {
        "weight": 2, "sources": "S1, S3",
        "riskier": [
            ("long_notice", _long_notice, "Long notice period (90 days or more) is easy to miss"),
        ],
        "less_risky": [
            ("short_notice", _short_notice, "Short notice period (30 days or less)"),
        ],
    },
    "Ip Ownership Assignment": {
        "weight": 4, "sources": "S1, S4",
        "riskier": [
            ("all_right_title_interest", _regex(r"\ball (?:of (?:its|their) )?right,? title,? and interest\b"),
             "Transfers \"all right, title and interest\""),
            ("work_made_for_hire", _regex(r"\bworks? made for hire\b|\bwork for hire\b"), "Treated as \"work made for hire\""),
            ("broad_definition", _regex(r"\bimprovements?\b|\bderivative works?\b|\bmodifications?\b|\bbackground (?:ip|intellectual)"),
             "Covers improvements, modifications or background IP"),
        ],
        "less_risky": [],
    },
    "Most Favored Nation": {
        "weight": 3, "sources": "S1, S4",
        "riskier": [
            ("open_ended_comparison", _without(r"\b(?:favou?rabl\w*|lower|less|better|prices?|terms?|rates?)\b.{0,60}\bany (?:other )?(?:customer|third part(?:y|ies)|"
                                               r"licensee|distributor|person|entity|purchaser|reseller)s?\b",
                                               r"\bsimilar(?:ly situated)?\b|\bcomparable\b|\blike (?:quantit|volume)"),
             "Compares against anyone else with no defined comparison group"),
        ],
        "less_risky": [
            ("defined_comparison", _regex(r"\bsimilar(?:ly situated)?\b|\bcomparable\b|\blike (?:quantit|volume)|\bsame or (?:similar|lesser)"),
             "Defines what the terms are compared against"),
        ],
    },
    "Liquidated Damages": {
        "weight": 3, "sources": "S1, S9",
        "riskier": [
            ("large_fixed_amount", _money_at_least(1_000_000), "Large fixed amount ($1 million or more)"),
            ("any_breach", _regex(r"\b(?:for|upon|in the event of|on|in case of) (?:any|each|every) (?:breach|failure|default|violation)\b"),
             "Payable for any breach, however minor"),
            ("punitive_wording", _without(r"\bpenalt(?:y|ies)\b|\bpunitive\b", NOT_A_PENALTY),
             "Wording reads as a penalty"),
        ],
        "less_risky": [
            ("formula", _regex(r"\d+(?:\.\d+)? ?%|\bpercent\b|\btimes (?:the|its)\b|\bequal to\b.{0,60}\b(?:fees|price|amount|compensation|charges)"),
             "Tied to a formula"),
            ("capped", _regex(r"\bshall not exceed\b|\bup to a maximum\b|\bmaximum (?:of|amount)\b|\bcapped\b"), "Capped"),
            ("reasonable_estimate", _regex(NOT_A_PENALTY + r"|\breasonable (?:pre-?)?estimate\b"),
             "Says it is a reasonable estimate, not a penalty"),
        ],
    },
    "Insurance": {
        "weight": 2, "sources": "S1 only (needs a source)",
        "riskier": [
            ("high_coverage", _money_at_least(5_000_000), "High required coverage ($5 million or more)"),
            ("additional_insured", _regex(r"\badditional(?:ly)? insured\b"), "Requires naming the other party as additional insured"),
        ],
        "less_risky": [],
    },
    "Audit Rights": {
        "weight": 2, "sources": "S1, S4",
        "riskier": [
            ("any_time", _regex(r"\b(?:audit|inspect|examin|access|review)\w*\b.{0,80}\bat (?:any time|all times)\b"
                                r"(?! during (?:the )?(?:term|normal|regular|business))|\bat (?:any time|all times)\b"
                                r"(?! during (?:the )?(?:term|normal|regular|business)).{0,80}\b(?:audit|inspect|examin|access)"),
             "Audit can happen at any time"),
            ("without_notice", _regex(r"\bwithout (?:prior |advance )?notice\b"), "No notice required before an audit"),
        ],
        "less_risky": [
            ("frequency_limit", _regex(r"\bonce (?:per|in any|in each|each|a|every) (?:calendar |fiscal |contract )?(?:year|twelve|12)|"
                                       r"\bnot more (?:frequently|often) than\b|\bno more than (?:one|once|1)\b|\bannual(?:ly)?\b"),
             "Limited frequency (e.g. once a year)"),
            ("notice_required", _regex(r"\b(?:upon|with|on|after|giving) (?:at least )?(?:\w+ )?(?:\(\d+\) )?(?:days'?|business days'?)? ?"
                                       r"(?:reasonable )?(?:prior |advance )?(?:written )?notice\b|\breasonable (?:prior |advance )?(?:written )?notice\b"),
             "Notice required before an audit"),
        ],
    },
}

# Cap On Liability is flag-only: a cap is protective, so it has no weight (table: "— (flag only)").
CAP = "Cap On Liability"
CAP_SOURCES = "S1, S3, S4"
CAP_AMOUNT = re.compile(
    r"(?:US\s?\$|\$|USD|U\.S\.\s?dollars|\bdollars\b|€|£|\bEUR\b|\bRMB\b)|"
    r"\b(?:exceed\w*|in excess|limited to|maximum(?! extent)|up to|capped at)\b.{0,100}?"
    r"(?:\b(?:amounts?|fees?|charges?|price|paid|payable|sums?|compensation|royalt\w*|purchase|value|percent)\b|"
    r"\d+(?:\.\d+)? ?%|\[\s*\*+\s*\])",
    re.IGNORECASE)
DAMAGES_EXCLUSION = re.compile(
    r"\b(?:indirect|consequential|incidental|special|punitive|exemplary)\b.{0,120}\b(?:damages?|loss(?:es)?)\b|"
    r"\blost profits\b|\bloss\b.{0,40}\bof (?:\w+ )?profits?\b",
    re.IGNORECASE)
CAP_EXCLUSIONS = {**BROAD_CARVE_OUTS, "fraud or misconduct": NARROW_CARVE_OUTS,
                  "bodily injury": r"\bbodily injur|\bpersonal injur|\bdeath\b"}

NOT_SCORED = {
    # Basic information
    "Document Name", "Parties", "Agreement Date", "Effective Date", "Expiration Date", "Governing Law",
    # Licensing details
    "License Grant", "Non-Transferable License", "Affiliate License-Licensor", "Affiliate License-Licensee",
    "Unlimited/All-You-Can-Eat-License", "Irrevocable Or Perpetual License", "Source Code Escrow",
    # Other commercial terms
    "No-Solicit Of Customers", "Competitive Restriction Exception", "No-Solicit Of Employees",
    "Non-Disparagement", "Rofr/Rofo/Rofn", "Revenue/Profit Sharing", "Price Restrictions",
    "Minimum Commitment", "Volume Restriction", "Joint Ip Ownership", "Post-Termination Services",
    "Warranty Duration", "Covenant Not To Sue", "Third Party Beneficiary",
}

ALL_CATEGORIES = set(RULES) | {CAP} | NOT_SCORED
assert len(RULES) == 13, f"expected 13 scored categories, got {len(RULES)}"
assert len(NOT_SCORED) == 27, f"expected 27 unscored categories, got {len(NOT_SCORED)}"
assert len(ALL_CATEGORIES) == 41, "scored + Cap On Liability + not scored must cover all 41 CUAD categories"
for _cat, _rule in RULES.items():
    assert MIN_SCORE <= _rule["weight"] <= MAX_SCORE, f"{_cat}: weight out of range"
    _names = [s[0] for s in _rule["riskier"] + _rule["less_risky"]]
    assert len(_names) == len(set(_names)), f"{_cat}: duplicate signal names"


# --------------------------------------------------------------------------- scoring

def _confidence_reason(prob: float | None) -> list[str]:
    if prob is None:
        return []
    assert 0.0 <= prob <= 1.0, f"prob must be in [0, 1], got {prob}"
    if prob < LOW_CONFIDENCE:
        return [f"Model confidence is low ({prob:.2f}) — confirm this clause is really there."]
    return []


def cap_flags(evidence_text: str) -> list[str]:
    """Flags for a found Cap On Liability clause. Each flag is a reason string."""
    amount = CAP_AMOUNT.search(evidence_text)
    if amount:
        flags = [f"Cap amount or formula found: \"{_snippet(evidence_text, amount.start(), amount.end())}\"."]
    elif DAMAGES_EXCLUSION.search(evidence_text):
        flags = ["Excludes some types of damages (e.g. consequential) but no maximum amount or formula "
                 "was found — check."]
    else:
        flags = ["Cap On Liability present but no amount or formula found — check."]
    exclusions = [name for name, p in CAP_EXCLUSIONS.items() if re.search(p, evidence_text, re.IGNORECASE)]
    if len(exclusions) >= 3:
        flags.append(f"Many exclusions from the cap ({', '.join(exclusions)}) — check.")
    if re.search(r"\bservice (?:level )?credits?\b", evidence_text, re.IGNORECASE):
        flags.append("Mentions service credits — check whether they count toward the cap.")
    return flags


def score_clause(category: str, evidence_text: str, prob: float | None = None) -> tuple[float, list[str]]:
    """Score one found clause. Returns (score, reasons).

    ``score`` is 1-5 for the 13 risk categories and 0 for Cap On Liability (flag only).
    ``reasons`` always starts with the base weight and lists every signal that fired.
    Raises ValueError for categories the table does not score.
    """
    assert isinstance(evidence_text, str) and evidence_text.strip(), f"{category}: empty evidence text"
    if category == CAP:
        return 0.0, ["Cap On Liability is flag-only (a cap is protective), no risk score."] + \
            cap_flags(evidence_text) + _confidence_reason(prob)
    if category not in RULES:
        known = "not risk-scored" if category in NOT_SCORED else "not a CUAD category"
        raise ValueError(f"{category!r} is {known}; see docs/risk_factors.md")

    rule = RULES[category]
    weight = rule["weight"]
    reasons = [f"{category} found: base weight {weight} (sources {rule['sources']})."]
    adjustment = 0
    for sign, key in ((+1, "riskier"), (-1, "less_risky")):
        for _name, detect, reason in rule[key]:
            quote = detect(evidence_text)
            if quote:
                adjustment += sign * SIGNAL_STEP
                reasons.append(f"{'+' if sign > 0 else '-'}{SIGNAL_STEP}: {reason} (\"{quote}\").")
    limited = max(-MAX_ADJUSTMENT, min(MAX_ADJUSTMENT, adjustment))
    score = float(max(MIN_SCORE, min(MAX_SCORE, weight + limited)))
    if len(reasons) == 1:
        reasons.append("No riskier or less-risky signals found: score stays at the base weight.")
    elif score != weight + adjustment:
        reasons.append(f"Signals add up to {adjustment:+d}; score limited to {score:g} "
                       f"(net change at most ±{MAX_ADJUSTMENT}, score within {MIN_SCORE}-{MAX_SCORE}).")
    return score, reasons + _confidence_reason(prob)


def risk_bucket(score: float, low_max_score: int = LOW_MAX_SCORE,
                medium_max_score: int = MEDIUM_MAX_SCORE) -> str:
    """Map a 1-5 clause score to Low, Medium or High using configurable score boundaries."""
    for name, value in (("score", score), ("low_max_score", low_max_score),
                        ("medium_max_score", medium_max_score)):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not float(value).is_integer()):
            raise ValueError(f"{name} must be an integer score, got {value!r}")
    if not MIN_SCORE <= score <= MAX_SCORE:
        raise ValueError(f"score must be in {MIN_SCORE}-{MAX_SCORE}, got {score!r}")
    if not MIN_SCORE <= low_max_score < medium_max_score < MAX_SCORE:
        raise ValueError("bucket boundaries must satisfy 1 <= low_max_score < medium_max_score < 5")
    if score <= low_max_score:
        return "Low"
    if score <= medium_max_score:
        return "Medium"
    return "High"


def nearest_tertile_cutoffs(scores) -> tuple[int, int]:
    """Return score boundaries whose three tie-preserving buckets best approximate equal thirds.

    Candidate boundaries fall only between observed score values. Minimize the sum of squared
    bucket-count deviations from one third; ties prefer boundaries nearest the semantic 2/3 cutoffs.
    """
    values = list(scores)
    if not values:
        raise ValueError("scores must not be empty")
    for value in values:
        risk_bucket(value)
    values = [int(value) for value in values]
    observed = sorted(set(values))
    if len(observed) < 3:
        raise ValueError("at least three distinct scores are required to form three non-empty buckets")

    target = len(values) / 3
    candidates = []
    for low_max_score in observed[:-2]:
        for medium_max_score in observed[1:-1]:
            if medium_max_score <= low_max_score:
                continue
            counts = (
                sum(value <= low_max_score for value in values),
                sum(low_max_score < value <= medium_max_score for value in values),
                sum(value > medium_max_score for value in values),
            )
            imbalance = sum((count - target) ** 2 for count in counts)
            semantic_distance = abs(low_max_score - 2) + abs(medium_max_score - 3)
            candidates.append((imbalance, semantic_distance, low_max_score, medium_max_score))
    _imbalance, _semantic_distance, low_max_score, medium_max_score = min(candidates)
    return low_max_score, medium_max_score


def missing_clause_flags(found_categories) -> list[str]:
    """"Not found — check" flags for one contract. Missing clauses add no risk, only flags.

    Per the table, only two absences are flagged: no Cap On Liability, and Renewal Term without a
    Notice Period. Insurance is undecided in the table, so it is not flagged.
    """
    found = set(found_categories)
    unknown = found - ALL_CATEGORIES
    assert not unknown, f"unknown categories: {sorted(unknown)}"
    flags = []
    if CAP not in found:
        flags.append(FLAG_NO_CAP)
    if "Renewal Term" in found and "Notice Period To Terminate Renewal" not in found:
        flags.append(FLAG_RENEWAL_NO_NOTICE)
    return flags


def score_contracts(evidence: pd.DataFrame, contract_ids=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score every risk clause in ``evidence`` and flag missing ones per contract.

    ``evidence`` has one row per evidence span: contract_id, category, evidence_text and an
    optional prob. Spans of the same contract and category are joined and scored as one clause,
    so an amount in one span and a carve-out in another are read together.
    ``contract_ids`` lists every contract to report on, including ones with no evidence at all.
    Returns (clause_scores, contract_flags).
    """
    for column in ("contract_id", "category", "evidence_text"):
        assert column in evidence.columns, f"evidence is missing column {column!r}"
    unknown = set(evidence["category"]) - ALL_CATEGORIES
    assert not unknown, f"unknown categories: {sorted(unknown)}"
    if "prob" not in evidence.columns:
        evidence = evidence.assign(prob=None)
    contract_ids = sorted(set(evidence["contract_id"]) if contract_ids is None else set(contract_ids))
    assert set(evidence["contract_id"]) <= set(contract_ids), "evidence has contracts outside contract_ids"

    risk = evidence[evidence["category"].isin(set(RULES) | {CAP})]
    clauses = (risk.groupby(["contract_id", "category"], sort=True)
               .agg(evidence_text=("evidence_text", JOINER.join), prob=("prob", "max"), n_spans=("evidence_text", "size"))
               .reset_index())
    rows = []
    for c in clauses.itertuples(index=False):
        prob = None if pd.isna(c.prob) else float(c.prob)
        score, reasons = score_clause(c.category, c.evidence_text, prob)
        rows.append({"contract_id": c.contract_id, "category": c.category,
                     "weight": RULES[c.category]["weight"] if c.category in RULES else 0,
                     "score": score, "risk_bucket": risk_bucket(score) if c.category in RULES else None,
                     "reasons": " | ".join(reasons), "n_spans": c.n_spans,
                     "prob": prob, "evidence_text": c.evidence_text})
    clause_scores = pd.DataFrame(rows, columns=["contract_id", "category", "weight", "score", "risk_bucket",
                                                "reasons", "n_spans", "prob", "evidence_text"])

    found = evidence.groupby("contract_id")["category"].apply(set).to_dict()
    flag_rows = []
    for contract_id in contract_ids:
        scored = clause_scores[(clause_scores["contract_id"] == contract_id) & (clause_scores["weight"] > 0)]
        top = scored.sort_values(["score", "weight"], ascending=False).head(1)
        flag_rows.append({
            "contract_id": contract_id,
            "n_risk_clauses": len(scored),
            "max_score": float(top["score"].iloc[0]) if len(top) else 0.0,
            "top_category": top["category"].iloc[0] if len(top) else "",
            "not_found_flags": " | ".join(missing_clause_flags(found.get(contract_id, set()))),
        })
    return clause_scores, pd.DataFrame(flag_rows)


# --------------------------------------------------------------------------- gold-span run

def load_gold_evidence(data_dir: Path, split: str) -> tuple[pd.DataFrame, list[str]]:
    """Gold CUAD answer spans for one split, as evidence rows (prob is None for gold)."""
    ids = [x for x in (SPLITS_DIR / f"{split}_contracts.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(ids) == len(set(ids)), f"duplicate contract ids in {split} split"
    clean = pd.read_parquet(data_dir / "clean_df.parquet")
    gold = clean[clean["contract_id"].isin(ids) & ~clean["is_impossible"]]
    gold = gold.sort_values(["contract_id", "category", "annotation_start"])
    gold = gold.rename(columns={"annotation_text": "evidence_text"})[["contract_id", "category", "evidence_text"]]
    assert set(gold["category"]) <= ALL_CATEGORIES, "gold data has categories the rules do not know"
    return gold.reset_index(drop=True), ids


def signals_fired(clause_scores: pd.DataFrame) -> pd.DataFrame:
    """How often each rule and signal fired, so rules that never fire are easy to spot."""
    rows = []
    for category, rule in RULES.items():
        clauses = clause_scores[clause_scores["category"] == category]
        rows.append({"category": category, "signal": "(rule: clause found)", "direction": "base",
                     "reason": f"base weight {rule['weight']}", "times_fired": len(clauses),
                     "share_of_clauses": 1.0 if len(clauses) else 0.0})
        for key, sign in (("riskier", "+"), ("less_risky", "-")):
            for name, detect, reason in rule[key]:
                n = sum(bool(detect(t)) for t in clauses["evidence_text"])
                rows.append({"category": category, "signal": name, "direction": sign, "reason": reason,
                             "times_fired": n, "share_of_clauses": n / len(clauses) if len(clauses) else 0.0})
    cap = clause_scores[clause_scores["category"] == CAP]
    for label, test in (("amount or formula found", lambda t: bool(CAP_AMOUNT.search(t))),
                        ("damages excluded, no amount", lambda t: not CAP_AMOUNT.search(t) and bool(DAMAGES_EXCLUSION.search(t))),
                        ("no amount or formula", lambda t: not CAP_AMOUNT.search(t) and not DAMAGES_EXCLUSION.search(t)),
                        ("many exclusions", lambda t: any(f.startswith("Many exclusions") for f in cap_flags(t))),
                        ("service credits", lambda t: any(f.startswith("Mentions service") for f in cap_flags(t)))):
        n = sum(test(t) for t in cap["evidence_text"])
        rows.append({"category": CAP, "signal": label, "direction": "flag", "reason": label, "times_fired": n,
                     "share_of_clauses": n / len(cap) if len(cap) else 0.0})
    return pd.DataFrame(rows)


def pick_sample_contracts(clause_scores: pd.DataFrame, contract_flags: pd.DataFrame, minimum: int = 5) -> list[str]:
    """Few contracts that together show every rule, the cap flag and both "Not found" flags.

    Greedy cover over items (category found, missing-clause flag); ties broken by contract id
    so the sample is reproducible. Tops up to ``minimum`` contracts with the highest-scoring ones.
    """
    items = {cid: set() for cid in contract_flags["contract_id"]}
    for row in clause_scores.itertuples(index=False):
        items[row.contract_id].add(row.category)
    for row in contract_flags.itertuples(index=False):
        for flag in filter(None, row.not_found_flags.split(" | ")):
            items[row.contract_id].add(flag)
    wanted = set(RULES) | {CAP, FLAG_NO_CAP, FLAG_RENEWAL_NO_NOTICE}
    chosen, left = [], set(wanted)
    while left:
        best = max(sorted(items), key=lambda cid: len(items[cid] & left))
        assert items[best] & left, f"no contract shows: {sorted(left)}"
        chosen.append(best)
        left -= items[best]
    ranked = contract_flags.sort_values(["max_score", "n_risk_clauses", "contract_id"], ascending=[False, False, True])
    for cid in ranked["contract_id"]:
        if len(chosen) >= minimum:
            break
        if cid not in chosen:
            chosen.append(cid)
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--split", default="train", choices=("train", "tune", "val"),
                        help="contracts to score with gold spans (default: train, where the rules were written)")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--min-contracts", type=int, default=5)
    args = parser.parse_args()

    gold, ids = load_gold_evidence(args.data_dir, args.split)
    clause_scores, contract_flags = score_contracts(gold, ids)
    sample = pick_sample_contracts(clause_scores, contract_flags, args.min_contracts)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    order = {cid: i for i, cid in enumerate(sample)}
    sample_clauses = clause_scores[clause_scores["contract_id"].isin(order)].copy()
    sample_clauses["_order"] = sample_clauses["contract_id"].map(order)
    sample_clauses = sample_clauses.sort_values(["_order", "score"], ascending=[True, False]).drop(columns="_order")
    sample_clauses.to_csv(args.output_dir / "sample_clause_scores.csv", index=False)
    sample_flags = contract_flags.set_index("contract_id").loc[sample].reset_index()
    sample_flags.to_csv(args.output_dir / "sample_contract_flags.csv", index=False)
    fired = signals_fired(clause_scores)
    fired.insert(0, "split", args.split)
    fired.to_csv(args.output_dir / "signals_fired.csv", index=False)

    print(f"{args.split}: {len(ids)} contracts, {len(clause_scores)} risk clauses scored "
          f"({(clause_scores['weight'] > 0).sum()} scored, {(clause_scores['category'] == CAP).sum()} cap flag-only)")
    print(f"sample: {len(sample)} contracts, {len(sample_clauses)} clauses -> {args.output_dir}")
    never = fired[(fired["times_fired"] == 0)]
    if len(never):
        print("signals that never fired:", ", ".join(f"{r.category}/{r.signal}" for r in never.itertuples()))


if __name__ == "__main__":
    main()
