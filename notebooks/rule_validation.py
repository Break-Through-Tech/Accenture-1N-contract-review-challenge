"""Risk validation and threshold sensitivity (issue #37).

How well do the rules (#33) and buckets (#34) agree with the hand scores from the team validation set (#36)?

Reads the #36 clause sample and annotator files (``data/annotations/``) and writes to
``results/rule_validation/``:

- summary.json              headline numbers: rules vs consensus and vs each annotator, next to the agreement
                            between annotators, with bootstrap 95% intervals
- confusion_gold.csv        rule bucket x consensus bucket, gold spans
- sensitivity.csv           agreement when the Medium/High cutoffs move by -20%, -10%, 0, +10%, +20%
- gold_vs_model.csv         per sampled clause: rule score from the gold span and from the model's evidence
                            (#32 saved predictions), next to the consensus
- category_bias.csv         per category: mean rule score minus mean consensus score

The #36 helpers (reading annotations, consensus, kappa, Spearman) are imported, not copied. Nothing here
changes the rules or the cutoffs: the clauses are from validation contracts, so tuning on them would leak.

Run from the repository root:

    python notebooks/rule_validation.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import clause_confidence as CC
import risk_rules as R
import risk_validation_set as V

REPO_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_DIR / "results" / "rule_validation"
PREDICTIONS = REPO_DIR / "results" / "evidence_span_extraction" / "regex" / "predictions.csv"
BUCKETS = ("Low", "Medium", "High")
MEDIUM_FROM = R.LOW_MAX_SCORE + 1        # #34: Medium from 3
HIGH_FROM = R.MEDIUM_MAX_SCORE + 1       # #34: High from 4
SHIFTS = (-0.2, -0.1, 0.0, 0.1, 0.2)
N_BOOTSTRAP = 2000
SEED = 0


def bucket_from(score: float, medium_from: float, high_from: float) -> str:
    """Bucket with continuous cutoffs (score >= high_from is High), so cutoffs can move by a percentage."""
    assert medium_from < high_from, "medium_from must be below high_from"
    return "High" if score >= high_from else "Medium" if score >= medium_from else "Low"


def agreement(rule_scores, rule_buckets, ref_scores, ref_buckets) -> dict:
    rule_buckets, ref_buckets = np.asarray(rule_buckets), np.asarray(ref_buckets)
    return {"spearman": V.spearman(rule_scores, ref_scores),
            "cohen_kappa": V.cohen_kappa(rule_buckets, ref_buckets),
            "exact_bucket_match": float(np.mean(rule_buckets == ref_buckets)),
            "mean_abs_score_gap": float(np.mean(np.abs(np.asarray(rule_scores, float) - np.asarray(ref_scores, float))))}


def bootstrap_interval(fn, n: int, reps: int = N_BOOTSTRAP, seed: int = SEED) -> tuple[float, float]:
    """95% percentile interval of ``fn(index_array)`` over clause resamples."""
    rng = np.random.default_rng(seed)
    values = [fn(rng.integers(0, n, n)) for _ in range(reps)]
    values = [v for v in values if not np.isnan(v)]
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def load_reference(annotation_dir: Path = V.ANNOTATION_DIR):
    """(sample, annotator scores, annotator buckets, consensus) exactly as #36's ``analyze`` builds them."""
    sample = V.read_sample(annotation_dir)
    scores, buckets = V.read_annotations(annotation_dir, sample["clause_id"])
    tie_path = annotation_dir / V.TIE_FILE
    ties = pd.read_csv(tie_path, encoding=V.ENCODING, dtype=str) if tie_path.exists() else None
    consensus = V.build_consensus(scores, buckets, ties)
    unresolved = consensus.index[consensus["consensus_bucket"].isna()].tolist()
    assert not unresolved, f"consensus has unresolved bucket ties {unresolved}; resolve them in {V.TIE_FILE} first"
    return sample.set_index("clause_id"), scores, buckets, consensus


def gold_rule_scores(sample: pd.DataFrame) -> pd.Series:
    return pd.Series({cid: R.score_clause(c.category, c.evidence_text)[0] for cid, c in sample.iterrows()})


def model_rule_scores(sample: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Rule score from the model's own evidence for each sampled (contract, category), scored as the pipeline does.

    Evidence rows for the pair are joined in offset order. #32's fallback sentences are left out, and a clause
    with nothing else is "unconfirmed" and scored at its base weight (``clause_confidence``). ``found`` is False
    when the model didn't flag that category in that contract at all (a classifier miss for a gold clause).
    ``model_rule_score_fallback_text`` is the score from all rows, fallback sentences included, as before.
    """
    pred = predictions.sort_values(["contract_id", "category", "start"])
    is_fallback = pred["method"] == CC.FALLBACK_METHOD if "method" in pred else pd.Series(False, index=pred.index)
    every = pred.groupby(["contract_id", "category"])["evidence_text"].agg(R.JOINER.join)
    confirmed = pred[~is_fallback].groupby(["contract_id", "category"])["evidence_text"].agg(R.JOINER.join)
    rows = []
    for cid, c in sample.iterrows():
        key = (c.contract_id, c.category)
        found, ok = key in every.index, key in confirmed.index
        score = (R.score_clause(c.category, confirmed[key] if ok else CC.NO_WORDING)[0] if found else np.nan)
        rows.append({"clause_id": cid, "found": found, "confirmed": ok if found else None,
                     "model_rule_score": score,
                     "model_rule_score_fallback_text": R.score_clause(c.category, every[key])[0] if found else np.nan})
    return pd.DataFrame(rows).set_index("clause_id")


def human_level(scores: pd.DataFrame, buckets: pd.DataFrame) -> dict:
    """Mean agreement over annotator pairs: the ceiling the rules are compared against."""
    pairs = V.pairwise_agreement(scores, buckets)
    gaps = [float((scores[a] - scores[b]).abs().mean()) for a, b in zip(pairs["annotator_a"], pairs["annotator_b"])]
    return {"spearman": float(pairs["spearman_score"].mean()), "cohen_kappa": float(pairs["cohen_kappa_bucket"].mean()),
            "exact_bucket_match": float(pairs["exact_bucket_match"].mean()), "mean_abs_score_gap": float(np.mean(gaps))}


def rules_vs_annotators(rule_scores: pd.Series, rule_buckets: pd.Series, scores, buckets) -> dict:
    """Mean agreement between the rules and each annotator: the like-for-like comparison with ``human_level``."""
    per = [agreement(rule_scores, rule_buckets, scores[a], buckets[a]) for a in scores.columns]
    return {k: float(np.mean([p[k] for p in per])) for k in per[0]}


def sensitivity(rule_scores: pd.Series, consensus: pd.DataFrame, scores, buckets) -> pd.DataFrame:
    """Agreement when the Medium and High cutoffs move by each of SHIFTS (as a share of the #34 value)."""
    rows = []
    for dm in SHIFTS:
        for dh in SHIFTS:
            medium_from, high_from = MEDIUM_FROM * (1 + dm), HIGH_FROM * (1 + dh)
            if medium_from >= high_from:
                continue
            rb = rule_scores.map(lambda s: bucket_from(s, medium_from, high_from))
            vs_consensus = agreement(rule_scores, rb, consensus["consensus_score"], consensus["consensus_bucket"])
            vs_each = rules_vs_annotators(rule_scores, rb, scores, buckets)
            counts = rb.value_counts().reindex(BUCKETS).fillna(0).astype(int)
            rows.append({"medium_shift": dm, "high_shift": dh, "medium_from": round(medium_from, 2),
                         "high_from": round(high_from, 2),
                         "same_buckets_as_34": bool((rb == rule_scores.map(
                             lambda s: bucket_from(s, MEDIUM_FROM, HIGH_FROM))).all()),
                         "rule_low": counts["Low"], "rule_medium": counts["Medium"], "rule_high": counts["High"],
                         "kappa_vs_consensus": vs_consensus["cohen_kappa"],
                         "exact_match_vs_consensus": vs_consensus["exact_bucket_match"],
                         "mean_kappa_vs_annotators": vs_each["cohen_kappa"]})
    return pd.DataFrame(rows)


def run(annotation_dir: Path, predictions_path: Path, output_dir: Path) -> dict:
    sample, scores, buckets, consensus = load_reference(annotation_dir)
    consensus = consensus.loc[sample.index]
    rule = gold_rule_scores(sample)
    rule_bucket = rule.map(R.risk_bucket)
    cons_score, cons_bucket = consensus["consensus_score"], consensus["consensus_bucket"]
    n = len(sample)

    gold = agreement(rule, rule_bucket, cons_score, cons_bucket)
    ci = {
        "spearman": bootstrap_interval(lambda i: V.spearman(rule.iloc[i], cons_score.iloc[i]), n),
        "cohen_kappa": bootstrap_interval(lambda i: V.cohen_kappa(rule_bucket.iloc[i], cons_bucket.iloc[i]), n),
    }
    confusion = pd.crosstab(rule_bucket.rename("rule_bucket"), cons_bucket.rename("consensus_bucket"))
    confusion = confusion.reindex(index=BUCKETS, columns=BUCKETS).fillna(0).astype(int)

    predictions = pd.read_csv(predictions_path)
    model = model_rule_scores(sample, predictions)
    found = model["found"]
    m_score = model.loc[found, "model_rule_score"]
    m_bucket = m_score.map(R.risk_bucket)
    model_vs_consensus = agreement(m_score, m_bucket, cons_score[found], cons_bucket[found])
    gold_same_clauses = agreement(rule[found], rule_bucket[found], cons_score[found], cons_bucket[found])
    old_score = model.loc[found, "model_rule_score_fallback_text"]
    model_fallback_text = agreement(old_score, old_score.map(R.risk_bucket), cons_score[found], cons_bucket[found])

    table = sample[["contract_id", "category"]].join(
        pd.DataFrame({"gold_rule_score": rule, "gold_rule_bucket": rule_bucket})).join(model).join(
        consensus[["consensus_score", "consensus_bucket"]])
    table["model_rule_bucket"] = table["model_rule_score"].map(lambda s: R.risk_bucket(s) if pd.notna(s) else None)
    bias = (table.groupby("category").agg(n_clauses=("gold_rule_score", "size"),
                                          table_weight=("category", lambda c: R.RULES[c.iloc[0]]["weight"]),
                                          mean_rule_score=("gold_rule_score", "mean"),
                                          mean_consensus_score=("consensus_score", "mean"))
            .assign(rule_minus_consensus=lambda d: d["mean_rule_score"] - d["mean_consensus_score"])
            .sort_values("rule_minus_consensus", ascending=False).reset_index())

    summary = {
        "n_clauses": n,
        "n_contracts": int(sample["contract_id"].nunique()),
        "annotators": list(scores.columns),
        "cutoffs_34": {"medium_from": MEDIUM_FROM, "high_from": HIGH_FROM},
        "human_level_mean_over_annotator_pairs": human_level(scores, buckets),
        "rules_vs_each_annotator_mean": rules_vs_annotators(rule, rule_bucket, scores, buckets),
        "rules_vs_consensus_gold": gold,
        "rules_vs_consensus_gold_95ci": ci,
        "bucket_counts": {"rules": rule_bucket.value_counts().reindex(BUCKETS).fillna(0).astype(int).to_dict(),
                          "consensus": cons_bucket.value_counts().reindex(BUCKETS).fillna(0).astype(int).to_dict()},
        "model": {
            "clauses_found_by_model": int(found.sum()),
            "clauses_missed_by_model": int((~found).sum()),
            "clauses_found_unconfirmed": int((~model.loc[found, "confirmed"].astype(bool)).sum()),
            "rules_vs_consensus_model_evidence": model_vs_consensus,
            "rules_vs_consensus_model_evidence_scoring_fallback_text": model_fallback_text,
            "rules_vs_consensus_gold_same_clauses": gold_same_clauses,
            "gold_vs_model_rule_score_same": float((rule[found] == m_score).mean()),
            "gold_vs_model_rule_bucket_same": float((rule_bucket[found] == m_bucket).mean()),
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    confusion.to_csv(output_dir / "confusion_gold.csv")
    sensitivity(rule, consensus, scores, buckets).to_csv(output_dir / "sensitivity.csv", index=False)
    table.reset_index().to_csv(output_dir / "gold_vs_model.csv", index=False)
    bias.to_csv(output_dir / "category_bias.csv", index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotation-dir", type=Path, default=V.ANNOTATION_DIR)
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    summary = run(args.annotation_dir, args.predictions, args.output_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
