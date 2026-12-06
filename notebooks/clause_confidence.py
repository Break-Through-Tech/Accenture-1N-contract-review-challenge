"""Confidence for each found clause, and unconfirmed clauses kept out of the risk score.

The classifier flags a chunk for a category; #32 then looks in that chunk for wording typical of the category.
When it finds some, the clause is **confirmed** and that wording is the evidence. When it finds none, #32 falls
back to the chunk's longest sentence. On tune, that fallback sentence overlapped the real clause only 13% of
the time, and many of those flags were wrong. A clause whose every evidence row is that fallback is
**unconfirmed**:

- its fallback sentence is never shown and never scored (no rule signals can fire on unrelated text), so its
  risk score is just the category's base weight;
- it's listed with its confidence, but how much it adds to the contract's risk points is set by
  ``UNCONFIRMED_POLICY``, chosen on tune (see ``main``).

**Confidence** = how often a clause like this one is really in the contract: the share of tune clauses in the
same group (confirmed or not; model probability at least ``PROB_SPLIT`` or not) whose category is in the
contract's CUAD gold labels. The groups and the probability split (the rules' existing 0.5) were fixed before
measuring, and the rates come from the 66 tune contracts only, so validation can report them honestly. The
confidence is about whether the clause is *there*; how well the rules score a clause that is there is a separate
question (#37, ``results/rule_validation/``).

Run from the repository root to re-measure the rates and compare the policies on tune (no validation contracts):

    python notebooks/clause_confidence.py
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import risk_rules as R

REPO_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_DIR / "results" / "clause_confidence"
FALLBACK_METHOD = "longest_sentence_fallback"   # evidence_span_extraction's method name for the fallback sentence
NO_WORDING = "No supporting wording found."    # scored in place of a fallback sentence: fires no rule signal (tested)
PROB_SPLIT = R.LOW_CONFIDENCE                   # 0.5, the rules' existing "confidence is low" line

# Share of tune clauses really in the contract, per (confirmed, prob >= PROB_SPLIT). Written by ``main`` to
# results/clause_confidence/confidence_rates.csv; a test checks the two agree.
CONFIDENCE_RATES = {
    (True, True): 544 / 560,     # 0.97 -> High     (measured on tune with the frozen cut-offs, round 2)
    (True, False): 58 / 73,      # 0.79 -> Medium
    (False, True): 96 / 113,     # 0.85 -> Medium
    (False, False): 136 / 301,   # 0.45 -> Low
}
HIGH_MIN, MEDIUM_MIN = 0.90, 0.60               # confidence label cut-offs on the rate, fixed in advance
# "Not found" flags that aren't raised from model output. The classifier rarely finds a separate notice-period
# clause even when there is one (it's often inside the renewal sentence), so on the 66 tune contracts the
# "Renewal found but no notice period" flag was wrong 14 of 19 times and missed 5 of 10 real cases. Four
# variants, fixed in advance (only confirmed renewals; not when the renewal wording mentions notice; both; drop),
# were compared with the flag from gold spans, choosing the fewest false + missed flags: dropping it won
# (10 errors vs 13-19) and changed no tune priority. Gold-span scoring keeps the flag (risk_rules).
MODEL_DROPPED_FLAGS = (R.FLAG_RENEWAL_NO_NOTICE,)
POLICIES = ("score_fallback_text", "base_weight", "confirmed_only", "confidence_weighted")
# Chosen on tune with the v1 weights: unconfirmed clauses count in full at their base weight. Dropping them
# found 1 of 14 gold Review-first contracts, and weighting them by confidence found 6; base weight found 11, the
# same as scoring the fallback sentence, without reading unrelated text. Under rules v2 the comparison
# (results/clause_confidence/policy_comparison_tune.csv) has only 6 gold Review-first contracts and the policies
# are close (Spearman 0.90 vs 0.91); the choice wasn't re-opened, to avoid re-tuning on small differences.
UNCONFIRMED_POLICY = "base_weight"


# --------------------------------------------------------------------------- where to look

# Heading-like text: a short line of its own ("12.5 ASSIGNMENT", "ARTICLE XI. MISCELLANEOUS", "INSURANCE"), or a
# section number followed by an all-caps title inside running text ("4. EXCLUSIVITY OF ENDORSEMENT During ...").
# A pointer for the reviewer, not a parse: on a sample of train clauses it finds a heading before 28 of 40, and a
# few of those are an earlier section or a word in capitals that isn't a heading.
_LINE_HEADING = re.compile(r"(?m)^[ \t]*((?:ARTICLE|Article|SECTION|Section)\s+[\dIVXLC]+[.:]?[^\n]{0,70}"
                           r"|\d{1,2}(?:\.\d{1,2})*\.?[ \t]+[^\n]{2,70}|[A-Z][A-Z0-9'’&,/()\- ]{3,70})[ \t]*$")
_INLINE_HEADING = re.compile(r"(?<![\d.,$])\b((?:ARTICLE|SECTION)\s+[\dIVXLC]+\.?\s+[A-Z][A-Z'’&,/\- ]{2,60}[A-Z]"
                             r"|\d{1,2}(?:\.\d{1,2})*\.?\s+[A-Z][A-Z'’&,/\- ]{2,60}[A-Z])(?=[.:]?\s)")
HEADING_WINDOW = 4000    # characters searched back from the passage: about one model chunk (768 tokens)


def heading_before(text: str, pos: int, window: int = HEADING_WINDOW) -> str | None:
    """The last heading-like text in the ``window`` characters before ``pos``, or None."""
    best = None
    for rx in (_LINE_HEADING, _INLINE_HEADING):
        for m in rx.finditer(text, max(0, pos - window), pos):
            heading = " ".join(m.group(1).split())
            if sum(ch.isalpha() for ch in heading) >= 4 and (best is None or m.start() > best[0]):
                best = (m.start(), heading)
    return best[1] if best else None


def look_near(text: str, start: int) -> str:
    """Where a reviewer should look for an unconfirmed clause: nearest heading and position in the contract."""
    assert 0 <= start <= len(text), "passage start outside the contract text"
    where = f"about {round(100 * start / max(len(text), 1))}% through the contract"
    heading = heading_before(text, start)
    return f"near “{heading[:80]}”, {where}" if heading else where


# --------------------------------------------------------------------------- per clause

def clause_status(evidence: pd.DataFrame) -> pd.DataFrame:
    """One row per (contract, category): confirmed (any evidence row that isn't the fallback) and max prob.

    Gold evidence has no ``method`` column and counts as confirmed.
    """
    ev = evidence.assign(confirmed=evidence["method"] != FALLBACK_METHOD if "method" in evidence else True)
    if "prob" not in ev:
        ev = ev.assign(prob=np.nan)
    return (ev.groupby(["contract_id", "category"], sort=True)
            .agg(confirmed=("confirmed", "any"), prob=("prob", "max")).reset_index())


def confidence_label(rate: float) -> str:
    return "High" if rate >= HIGH_MIN else "Medium" if rate >= MEDIUM_MIN else "Low"


def confidence(confirmed: bool, prob: float | None, rates=None) -> float:
    """Estimated chance the clause is really in the contract (1.0 for gold evidence, which has no prob)."""
    if prob is None or pd.isna(prob):
        return 1.0
    rate = (rates or CONFIDENCE_RATES)[(bool(confirmed), float(prob) >= PROB_SPLIT)]
    assert rate is not None, "confidence rates not measured yet; run python notebooks/clause_confidence.py"
    return float(rate)


def unconfirmed_reason(category: str) -> str:
    if category == R.CAP:
        return "Flagged by the model, but no cap wording was found in the flagged passage — check."
    return ("Unconfirmed: flagged by the model, but no wording typical of this clause was found in the flagged "
            "passage, so nothing could be read and the score is the base weight.")


def scoring_evidence(evidence: pd.DataFrame) -> pd.DataFrame:
    """The evidence rows the rules should read: fallback sentences are dropped, and an unconfirmed clause
    gets one ``NO_WORDING`` row so it is still scored (at its base weight) and still counts as found."""
    status = clause_status(evidence)
    keep = evidence[evidence["method"] != FALLBACK_METHOD] if "method" in evidence else evidence
    unconfirmed = status.loc[~status["confirmed"], ["contract_id", "category", "prob"]].assign(evidence_text=NO_WORDING)
    columns = ["contract_id", "category", "evidence_text", "prob"]
    keep = keep.assign(prob=keep["prob"] if "prob" in keep else np.nan)[columns]
    return pd.concat([keep, unconfirmed[columns]], ignore_index=True)


def score_with_confidence(evidence: pd.DataFrame, contract_ids=None, policy: str | None = None,
                          rates=None, texts: dict[str, str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``risk_rules.score_contracts`` plus confirmed / confidence / points_weight columns per clause.

    ``points_weight`` is how much of the clause's points ``contract_scoring.triage`` counts:
    1 for confirmed clauses, and for unconfirmed ones whatever ``policy`` says.
    With ``texts`` (contract id -> cleaned text) and evidence offsets, each unconfirmed clause also gets where
    the model flagged it (``passage_start``, ``passage_end``, from its most probable fallback row) and a
    ``look_near`` pointer for the reviewer.
    """
    policy = policy or UNCONFIRMED_POLICY
    assert policy in POLICIES, f"unknown policy {policy!r}"
    if policy == "score_fallback_text":           # #32/#39 before this change, kept for the comparison
        base = evidence.assign(prob=evidence["prob"] if "prob" in evidence else np.nan)
        clauses, flags = R.score_contracts(base[["contract_id", "category", "evidence_text", "prob"]], contract_ids)
    else:
        clauses, flags = R.score_contracts(scoring_evidence(evidence), contract_ids)
    status = clause_status(evidence).set_index(["contract_id", "category"])
    keys = list(zip(clauses["contract_id"], clauses["category"]))
    clauses["confirmed"] = [bool(status.loc[k, "confirmed"]) for k in keys]
    clauses["confidence"] = [confidence(c, p, rates) for c, p in zip(clauses["confirmed"], clauses["prob"])]
    clauses["confidence_label"] = clauses["confidence"].map(confidence_label)
    unconfirmed_weight = {"score_fallback_text": 1.0, "base_weight": 1.0, "confirmed_only": 0.0}
    clauses["points_weight"] = [
        1.0 if ok else (conf if policy == "confidence_weighted" else unconfirmed_weight[policy])
        for ok, conf in zip(clauses["confirmed"], clauses["confidence"])]
    if policy != "score_fallback_text":
        clauses.loc[~clauses["confirmed"], "evidence_text"] = ""
        unconfirmed = ~clauses["confirmed"]
        clauses.loc[unconfirmed, "reasons"] = [   # keep the base-weight line, replace what the rules read
            f"{r.split(' | ')[0]} | {unconfirmed_reason(c)}"
            for r, c in zip(clauses.loc[unconfirmed, "reasons"], clauses.loc[unconfirmed, "category"])]
    if "method" in evidence:   # model output, not gold spans
        flags["not_found_flags"] = flags["not_found_flags"].fillna("").map(
            lambda text: " | ".join(f for f in text.split(" | ") if f and f not in MODEL_DROPPED_FLAGS))
    clauses["passage_start"], clauses["passage_end"], clauses["look_near"] = np.nan, np.nan, ""
    if texts is not None and "start" in evidence and policy != "score_fallback_text":
        fallback = evidence[evidence["method"] == FALLBACK_METHOD].sort_values("prob", ascending=False)
        first = fallback.drop_duplicates(["contract_id", "category"]).set_index(["contract_id", "category"])
        for i in clauses.index[~clauses["confirmed"]]:
            row = first.loc[(clauses.at[i, "contract_id"], clauses.at[i, "category"])]
            clauses.at[i, "passage_start"], clauses.at[i, "passage_end"] = int(row["start"]), int(row["end"])
            clauses.at[i, "look_near"] = look_near(texts[clauses.at[i, "contract_id"]], int(row["start"]))
    return clauses, flags


# --------------------------------------------------------------------------- tune measurement

def _ids(name: str) -> list[str]:
    from risk_validation_set import read_ids
    return read_ids(R.SPLITS_DIR / name)


def tune_evidence() -> pd.DataFrame:
    """#32-style evidence for the 66 tune contracts, built with the pipeline's own stages from the saved
    tune probabilities (``results/<run>/tune_probs.parquet``)."""
    import triage_pipeline as P
    from cuad_cleaning import clean_text_with_map
    from evidence_span_extraction import ENSEMBLE_RUNS
    frames = [pd.read_parquet(P.RESULTS_DIR / run / "tune_probs.parquet").set_index("chunk_id") for run in ENSEMBLE_RUNS]
    categories = [c for c in frames[0].columns if c != "contract_id"]
    assert set(frames[0].index) == set(frames[1].index), "tune probability files cover different chunks"
    probs = (frames[0][categories] + frames[1].loc[frames[0].index, categories]) / 2
    probs["contract_id"] = frames[0]["contract_id"]
    cutoffs = pd.read_csv(P.RESULTS_DIR / "error_analysis" / "selected_thresholds.csv").set_index("category")[
        "threshold_ensemble_top2"].astype(float)
    tune_ids = _ids("tune_contracts.txt")
    assert set(probs["contract_id"]) == set(tune_ids), "tune probabilities don't cover exactly the tune contracts"
    out = []
    for contract_id in tune_ids:
        raw = P.load_cuad_contract(contract_id)
        chunks = P.chunk(raw, contract_id)
        mine = probs[probs["contract_id"] == contract_id]
        assert set(mine.index) == set(chunks["chunk_id"]), f"{contract_id}: saved chunk ids differ from re-chunking"
        long = mine[categories].reset_index().melt(id_vars="chunk_id", var_name="category", value_name="prob")
        long["predicted"] = long["prob"] >= long["category"].map(cutoffs)
        pred = chunks.drop(columns="chunk_text").merge(long, on="chunk_id", validate="one_to_many")
        out.append(P.find_evidence(pred, chunks, clean_text_with_map(raw)[0]))
    return pd.concat(out, ignore_index=True)


def measure_rates(status: pd.DataFrame, gold_pairs: set) -> pd.DataFrame:
    status = status.assign(really_there=[(c, k) in gold_pairs for c, k in zip(status["contract_id"], status["category"])],
                           prob_high=status["prob"] >= PROB_SPLIT)
    rates = (status.groupby(["confirmed", "prob_high"])["really_there"].agg(clauses="size", really_there="sum")
             .reset_index())
    rates["rate"] = rates["really_there"] / rates["clauses"]
    rates["label"] = rates["rate"].map(confidence_label)
    return rates


def compare_policies(evidence: pd.DataFrame, tune_ids, gold_table: pd.DataFrame, rates) -> pd.DataFrame:
    """How close each policy's contract queue gets to the queue built from the gold spans of the same contracts."""
    import contract_scoring as C
    gold = gold_table.set_index("contract_id")
    gold_review = set(gold.index[gold["priority"] == "Review first"])
    rows = []
    for policy in POLICIES:
        clauses, flags = score_with_confidence(evidence, tune_ids, policy, rates)
        model = C.triage(clauses, flags).set_index("contract_id").loc[gold.index]
        review = set(model.index[model["priority"] == "Review first"])
        rows.append({
            "policy": policy,
            "spearman_points_vs_gold": float(spearmanr(model["risk_points"], gold["risk_points"])[0]),
            "same_priority": int((model["priority"] == gold["priority"]).sum()),
            "contracts": len(gold),
            "gold_review_first": len(gold_review),
            "review_first_found": len(review & gold_review),
            "review_first_extra": len(review - gold_review),
            "mean_abs_point_error": float((model["risk_points"] - gold["risk_points"]).abs().mean()),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    import contract_scoring as C
    from risk_validation_set import CUAD_JSON, load_gold_spans

    tune_ids = _ids("tune_contracts.txt")
    evidence = tune_evidence()
    gold_spans = load_gold_spans(CUAD_JSON, tune_ids)
    gold_pairs = set(zip(gold_spans["contract_id"], gold_spans["category"]))

    status = clause_status(evidence)
    rates = measure_rates(status, gold_pairs)
    rates.to_csv(args.output_dir / "confidence_rates.csv", index=False)
    print("Confidence rates on tune (clause = contract x category found by the model):")
    print(rates.round(3).to_string(index=False))
    rate_map = {(bool(r.confirmed), bool(r.prob_high)): float(r.rate) for r in rates.itertuples()}

    gold_clauses, gold_flags, _ = C.gold_clause_scores(["tune_contracts.txt"])
    comparison = compare_policies(evidence, tune_ids, C.triage(gold_clauses, gold_flags), rate_map)
    comparison.to_csv(args.output_dir / "policy_comparison_tune.csv", index=False)
    print("\nUnconfirmed-clause policies vs the gold-span queue, tune contracts:")
    print(comparison.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
