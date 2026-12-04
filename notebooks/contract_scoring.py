"""Contract-level triage score, review priority and report (issue #39).

Turns clause scores from ``risk_rules.score_contracts`` (#33, buckets from #34) into one score and one
review priority per contract, and writes the report a reviewer reads.

Contract score = **risk points**: for each risk-scored clause type found, the points its score sits above
Low (score 3 -> 1 point, 4 -> 2, 5 -> 3; Low clauses add nothing), summed over the contract. Two other
aggregations (highest clause score, number of High clauses) were compared on the gold train + tune spans;
see ``docs/contract_scoring.md`` and ``results/contract_scoring/method_comparison.csv``.

Priority:
- **Review first**: at least ``REVIEW_FIRST_MIN_POINTS`` risk points (about four High clauses' worth).
- **Low**: at most ``LOW_MAX_POINTS`` point, no High clause and no "Not found — check" flag.
- **Normal**: everything else.
Missing clauses never add points (the risk-factor table only flags them), but a contract with a
"Not found — check" flag is never Low, because a reviewer still has to check it.

Run from the repository root:

    python notebooks/contract_scoring.py

It compares the aggregation methods on gold train + tune spans and writes 3 sample reports for validation
contracts from the saved model predictions (#32). Validation contracts are not used to pick anything.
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
OUTPUT_DIR = REPO_DIR / "results" / "contract_scoring"
PREDICTIONS = REPO_DIR / "results" / "evidence_span_extraction" / "regex" / "predictions.csv"

REVIEW_FIRST_MIN_POINTS = 8
LOW_MAX_POINTS = 1
PRIORITIES = ("Review first", "Normal", "Low")
METHODS = ("risk_points", "max_score", "n_high")
CHOSEN_METHOD = "risk_points"
SNIPPET_CHARS = 400
SEED = 0


# --------------------------------------------------------------------------- scoring

def clause_points(score: float) -> float:
    """Points a clause adds to its contract: how far its score sits above Low (0 for Low clauses)."""
    assert R.MIN_SCORE <= score <= R.MAX_SCORE, f"clause score out of range: {score}"
    return max(0.0, float(score) - R.LOW_MAX_SCORE)


def _flag_list(flags) -> list[str]:
    if not isinstance(flags, str):
        return []
    return [f for f in flags.split(" | ") if f]


def _scored(clause_scores: pd.DataFrame) -> pd.DataFrame:
    """Risk-scored clauses only, with numeric columns even when there are none (an empty frame has no dtypes)."""
    scored = clause_scores.loc[clause_scores["weight"].astype(float) > 0].copy()
    scored["score"] = scored["score"].astype(float)
    # Share of a clause's points that counts (clause_confidence: unconfirmed clauses may count less). 1 = all.
    scored["points_weight"] = scored["points_weight"].astype(float) if "points_weight" in scored else 1.0
    return scored


def method_scores(clause_scores: pd.DataFrame, contract_ids) -> pd.DataFrame:
    """All three candidate contract scores, one row per contract (0 when nothing risk-scored was found)."""
    scored = _scored(clause_scores)
    out = pd.DataFrame(index=pd.Index(sorted(set(contract_ids)), name="contract_id"))
    by_contract = scored.groupby("contract_id")
    points = scored["score"].map(clause_points) * scored["points_weight"]
    out["risk_points"] = scored.assign(p=points).groupby("contract_id")["p"].sum()
    out["max_score"] = by_contract["score"].max()
    counted = scored["points_weight"] > 0
    out["n_high"] = scored.loc[counted & (scored["score"] > R.MEDIUM_MAX_SCORE)].groupby("contract_id").size()
    out["n_risk_clauses"] = by_contract.size()
    return out.fillna(0)


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def priority(points: float, n_high: int, n_missing: int) -> tuple[str, str]:
    """(priority, reason) for one contract. ``n_missing`` counts its "Not found — check" flags."""
    assert points >= 0 and n_high >= 0 and n_missing >= 0
    if points >= REVIEW_FIRST_MIN_POINTS:
        return "Review first", f"{points:g} risk points (Review first from {REVIEW_FIRST_MIN_POINTS})."
    if points <= LOW_MAX_POINTS and n_high == 0 and n_missing == 0:
        return "Low", f"{points:g} risk points, no High clause and no missing protection."
    if points <= LOW_MAX_POINTS and n_high == 0:
        return "Normal", f"Only {points:g} risk points, but {_plural(n_missing, 'missing protection')} to check."
    return "Normal", f"{points:g} risk points ({_plural(n_high, 'High clause')})."


def triage(clause_scores: pd.DataFrame, contract_flags: pd.DataFrame) -> pd.DataFrame:
    """One row per contract: risk points, priority, reason and rank (1 = open first).

    Takes the two outputs of ``risk_rules.score_contracts``. Ranked by priority, then risk points; ties go to
    more High clauses, higher top score, then contract id, so the ranking is reproducible.
    """
    for column in ("contract_id", "n_risk_clauses", "max_score", "top_category", "not_found_flags"):
        assert column in contract_flags.columns, f"contract_flags is missing {column!r}"
    assert contract_flags["contract_id"].is_unique, "duplicate contracts in contract_flags"
    ids = contract_flags["contract_id"].tolist()
    unknown = set(clause_scores["contract_id"]) - set(ids)
    assert not unknown, f"clause scores for contracts not in contract_flags: {sorted(unknown)[:3]}"

    m = method_scores(clause_scores, ids)
    flags = contract_flags.set_index("contract_id")
    out = pd.DataFrame(index=m.index)
    out["risk_points"] = m["risk_points"]
    out["n_high"] = m["n_high"].astype(int)
    scored = _scored(clause_scores)
    medium = (scored["points_weight"] > 0) & (scored["score"] > R.LOW_MAX_SCORE) & (scored["score"] <= R.MEDIUM_MAX_SCORE)
    out["n_medium"] = scored.loc[medium].groupby("contract_id").size().reindex(out.index).fillna(0).astype(int)
    out["n_risk_clauses"] = m["n_risk_clauses"].astype(int)
    out["max_score"] = m["max_score"]
    out["top_category"] = flags["top_category"].fillna("")
    out["not_found_flags"] = flags["not_found_flags"].fillna("")
    out["n_missing"] = out["not_found_flags"].map(lambda s: len(_flag_list(s)))
    labels = [priority(p, h, n) for p, h, n in zip(out["risk_points"], out["n_high"], out["n_missing"])]
    out["priority"] = [p for p, _ in labels]
    out["priority_reason"] = [r for _, r in labels]
    out = out.reset_index()
    out["_order"] = out["priority"].map({p: i for i, p in enumerate(PRIORITIES)})
    out = out.sort_values(["_order", "risk_points", "n_high", "max_score", "contract_id"],
                          ascending=[True, False, False, False, True], kind="stable").drop(columns="_order")
    out.insert(0, "rank", range(1, len(out) + 1))
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- method comparison

def compare_methods(clause_scores: pd.DataFrame, contract_ids, reps: int = 30, seed: int = SEED) -> pd.DataFrame:
    """How well each candidate score ranks contracts, without any risk labels.

    - tie_probability: chance two random contracts get the same score (lower ranks better);
    - rank_kept_*: Spearman between the full ranking and the ranking after simulated classifier misses
      (one clause dropped per contract, or 20% of clauses dropped at random), averaged over ``reps``;
    - spearman_with_n_clauses: how much the score just counts clause types (higher = more length-driven).
    """
    scored = _scored(clause_scores).reset_index(drop=True)
    full = method_scores(scored, contract_ids)
    kept = {m: ([], []) for m in METHODS}
    for rep in range(reps):
        one_miss = method_scores(scored.drop(scored.groupby("contract_id").sample(n=1, random_state=seed + rep).index),
                                 contract_ids)
        random_miss = method_scores(scored.sample(frac=0.8, random_state=seed + rep), contract_ids)
        for m in METHODS:
            kept[m][0].append(spearmanr(full[m], one_miss[m])[0])
            kept[m][1].append(spearmanr(full[m], random_miss[m])[0])
    rows = []
    for m in METHODS:
        rows.append({
            "method": m,
            "chosen": m == CHOSEN_METHOD,
            "distinct_values": int(full[m].nunique()),
            "tie_probability": float((full[m].value_counts(normalize=True) ** 2).sum()),
            "rank_kept_one_miss_per_contract": float(np.mean(kept[m][0])),
            "rank_kept_20pct_random_misses": float(np.mean(kept[m][1])),
            "spearman_with_n_clauses": float(spearmanr(full[m], full["n_risk_clauses"])[0]),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- report

def _snippet(text: str, limit: int = SNIPPET_CHARS) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " …"


def _md(text: str) -> str:
    """Escape characters that would break a Markdown table cell or start formatting."""
    return re.sub(r"([|*_`\[\]<>#])", r"\\\1", str(text))


def _has_prob(c) -> bool:
    return getattr(c, "prob", None) is not None and not pd.isna(c.prob)


def _unconfirmed(c) -> bool:
    return not getattr(c, "confirmed", True)


def _why(reasons: str) -> list[str]:
    """The reasons after the base-weight line, minus the rules' low-probability note (Confidence covers it)."""
    return [r for r in reasons.split(" | ")[1:] if not r.startswith("Model confidence is low")]


def _confidence_cell(c) -> str:
    if not _has_prob(c):
        return "—"
    if hasattr(c, "confidence"):
        return f"{c.confidence_label} ({c.confidence:.0%})<br>model {c.prob:.2f}"
    return f"model {c.prob:.2f}"


def _evidence_cell(c) -> str:
    if _unconfirmed(c):
        where = getattr(c, "look_near", "")
        return "None found: read the flagged passage" + (f", {_md(where)}." if where else ".")
    return _md(_snippet(c.evidence_text))


def render_report(contract_id: str, contract: pd.Series, clause_scores: pd.DataFrame,
                  found_categories, source: str, n_contracts: int | None = None) -> str:
    """Markdown report for one contract: score, priority, flagged clauses, liability cap, missing protections.

    ``contract`` is the contract's row from ``triage``. ``found_categories`` is every category found in the
    contract, including ones that aren't risk-scored. ``source`` says where the clauses came from.
    Clause tables from ``clause_confidence.score_with_confidence`` add a Confidence column, and clauses they mark
    unconfirmed (only #32's fallback sentence, which is never scored) show no evidence.
    ``n_contracts``: size of the queue the contract was ranked in; the rank is shown only when it's given.
    """
    mine = clause_scores[clause_scores["contract_id"] == contract_id]
    scored = _scored(mine).sort_values(["score", "weight", "category"], ascending=[False, False, True])
    cap = mine[mine["category"] == R.CAP]
    lines = [
        f"# Contract triage report: {_md(contract_id)}",
        "",
        f"- **Review priority: {contract['priority']}**"
        + (f" (rank {contract['rank']} of {n_contracts})" if n_contracts else "") + f". {contract['priority_reason']}",
        f"- **Risk points: {contract['risk_points']:g}** from {_plural(contract['n_risk_clauses'], 'risk clause type')} "
        f"found ({contract['n_high']} High, {contract['n_medium']} Medium).",
        f"- Clauses from: {source}.",
        "- Confidence = how often a clause like this (confirmed by its wording or not, model probability above "
        "or below 0.5) was really in the contract, on the tune contracts. Unconfirmed clauses show no evidence.",
        "",
        "## Flagged clauses",
        "",
    ]
    if scored.empty:
        lines.append("No risk-scored clause types were found.")
    else:
        lines += ["| Category | Bucket | Score | Confidence | Why | Evidence |", "|---|---|---|---|---|---|"]
        for c in scored.itertuples(index=False):
            why = "<br>".join(_md(r) for r in _why(c.reasons)) or "Base weight only."
            lines.append(f"| {_md(c.category)} | {R.risk_bucket(c.score)} | {c.score:g} | {_confidence_cell(c)} | "
                         f"{why} | {_evidence_cell(c)} |")
    lines += ["", "## Liability cap", ""]
    if cap.empty:
        lines.append("No Cap On Liability clause found (see Missing protections).")
    for c in cap.itertuples(index=False):
        lines += [f"- {_md(r)}" for r in _why(c.reasons)]
        if _has_prob(c):
            lines.append(f"- Confidence: {_confidence_cell(c).replace('<br>', ', ')}")
        lines.append(f"- Evidence: {_evidence_cell(c)}")
    lines += ["", "## Missing protections", ""]
    lines += [f"- {_md(x)}" for x in _flag_list(contract["not_found_flags"])] or ["- None."]
    other = sorted(set(found_categories) - set(R.RULES) - {R.CAP})
    lines += ["", "## Also found (not risk-scored)", "", ", ".join(other) if other else "None.", "",
              "---",
              "*Triage aid, not legal advice. Scores come from the team's risk-factor table "
              "(`docs/risk_factors.md`). \"Not found\" can mean the model missed a clause.*", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- run

def gold_clause_scores(split_files) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Rule scores for the gold CUAD spans of the given split files (read from the CUAD JSON in the repo)."""
    from risk_validation_set import CUAD_JSON, load_gold_spans, read_ids
    ids = [cid for f in split_files for cid in read_ids(R.SPLITS_DIR / f)]
    assert len(ids) == len(set(ids)), "a contract is in more than one split"
    spans = load_gold_spans(CUAD_JSON, ids).sort_values(["contract_id", "category", "annotation_start"])
    clause_scores, contract_flags = R.score_contracts(spans[["contract_id", "category", "evidence_text"]], ids)
    return clause_scores, contract_flags, ids


def pick_sample_contracts(table: pd.DataFrame) -> list[str]:
    """One validation contract per priority: the top-ranked Review first, the middle Normal, the first Low."""
    picks = []
    for p in PRIORITIES:
        rows = table[table["priority"] == p]
        assert len(rows), f"no {p} contract to show"
        picks.append(rows.iloc[0 if p != "Normal" else len(rows) // 2]["contract_id"])
    return picks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    out = args.output_dir
    (out / "sample_reports").mkdir(parents=True, exist_ok=True)

    # 1. Pick the method on gold train + tune spans (no validation contracts).
    clause_scores, contract_flags, ids = gold_clause_scores(["train_contracts.txt", "tune_contracts.txt"])
    comparison = compare_methods(clause_scores, ids)
    comparison.to_csv(out / "method_comparison.csv", index=False)
    table = triage(clause_scores, contract_flags)
    counts = table["priority"].value_counts().reindex(PRIORITIES).fillna(0).astype(int)
    pd.DataFrame({"priority": counts.index, "contracts": counts.values,
                  "share": (counts.values / len(table)).round(3)}).to_csv(out / "priority_counts_train_tune_gold.csv",
                                                                         index=False)
    print(comparison.round(3).to_string(index=False))
    print(f"train+tune gold priorities ({len(table)} contracts): {counts.to_dict()}")

    # 2. Three sample reports for validation contracts, from the saved model predictions (#32).
    from demo_data import load_predictions
    from risk_validation_set import VAL_IDS, read_ids
    val_ids = read_ids(VAL_IDS)
    pred = load_predictions(PREDICTIONS)
    assert set(pred["contract_id"]) <= set(val_ids), "predictions include non-validation contracts"
    from clause_confidence import score_with_confidence
    from demo_data import load_contract_texts
    v_clauses, v_flags = score_with_confidence(pred, val_ids, texts=load_contract_texts(val_ids))
    v_table = triage(v_clauses, v_flags)
    found = pred.groupby("contract_id")["category"].apply(set).to_dict()
    source = "ModernBERT ensemble_top2 predictions with regex evidence sentences (saved, issue #32)"
    for cid in pick_sample_contracts(v_table):
        row = v_table.set_index("contract_id").loc[cid].copy()
        report = render_report(cid, row, v_clauses, found.get(cid, set()), source, n_contracts=len(v_table))
        name = re.sub(r"[^A-Za-z0-9]+", "_", cid)[:80].strip("_")
        path = out / "sample_reports" / f"{row['priority'].lower().replace(' ', '_')}__{name}.md"
        path.write_text(report, encoding="utf-8")
        print(f"{row['priority']:>12}: {path.relative_to(REPO_DIR) if path.is_relative_to(REPO_DIR) else path}")


if __name__ == "__main__":
    main()
