"""Contract-level checks of the triage priority that need no risk labels.

The review priority (#39) is what a reviewer acts on, but there are no contract-level risk labels. These
checks use only CUAD's own clause labels:

1. **Weight sensitivity** (train + tune gold spans): move each category weight by -1 and +1 and count how
   many contracts change priority. It shows which weights drive the queue.
2. **Length confound** (train + tune gold): does the priority just measure how long the contract is? Risk
   points are summed, so longer contracts with more clause types could rank higher for that reason alone.
3. **Missing-protection flags** (validation, report only): how often the pipeline says "No limitation of
   liability found — check" (or "Renewal found but no notice period") when CUAD's gold labels show the
   clause is there, because the classifier missed it. Also the reverse.

Nothing here changes the rules or cutoffs. Run from the repository root:

    python notebooks/contract_level_checks.py
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

import contract_scoring as C
import risk_rules as R

REPO_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_DIR / "results" / "contract_scoring"
VALIDATION_QUEUE = REPO_DIR / "results" / "triage_pipeline" / "validation" / "contract_queue.csv"
FLAGS = (R.FLAG_NO_CAP, R.FLAG_RENEWAL_NO_NOTICE)


@contextmanager
def weight_moved(category: str, step: int):
    """Temporarily move one category's weight by ``step`` (kept within 1-5)."""
    old = R.RULES[category]["weight"]
    R.RULES[category]["weight"] = max(R.MIN_SCORE, min(R.MAX_SCORE, old + step))
    try:
        yield R.RULES[category]["weight"]
    finally:
        R.RULES[category]["weight"] = old


def priorities(evidence: pd.DataFrame, ids) -> pd.Series:
    clauses, flags = R.score_contracts(evidence, ids)
    return C.triage(clauses, flags).set_index("contract_id")["priority"]


def weight_sensitivity(evidence: pd.DataFrame, ids) -> pd.DataFrame:
    base = priorities(evidence, ids)
    rows = []
    for category in sorted(R.RULES):
        for step in (-1, +1):
            with weight_moved(category, step) as new_weight:
                moved = priorities(evidence, ids)
            changed = moved != base.loc[moved.index]
            rows.append({"category": category, "weight": R.RULES[category]["weight"], "step": step,
                         "new_weight": new_weight,
                         "contracts_changing_priority": int(changed.sum()),
                         "share": float(changed.mean()),
                         "into_review_first": int(((moved == "Review first") & changed).sum()),
                         "out_of_review_first": int(((base.loc[moved.index] == "Review first") & changed).sum())})
    return pd.DataFrame(rows)


def length_confound(evidence: pd.DataFrame, ids, lengths: pd.Series) -> dict:
    clauses, flags = R.score_contracts(evidence, ids)
    table = C.triage(clauses, flags).set_index("contract_id")
    n_categories = evidence.groupby("contract_id")["category"].nunique().reindex(table.index).fillna(0)
    chars = lengths.reindex(table.index)
    by_priority = chars.groupby(table["priority"]).median().reindex(C.PRIORITIES)
    return {
        "contracts": len(table),
        "spearman_points_vs_characters": float(spearmanr(table["risk_points"], chars)[0]),
        "spearman_points_vs_categories_found": float(spearmanr(table["risk_points"], n_categories)[0]),
        "median_characters_by_priority": {p: (None if pd.isna(v) else int(v)) for p, v in by_priority.items()},
        "priority_counts": table["priority"].value_counts().reindex(C.PRIORITIES).fillna(0).astype(int).to_dict(),
    }


def flag_errors(model_queue: pd.DataFrame, gold_flags: pd.DataFrame) -> dict:
    """Missing-protection flags from the model vs from the gold spans of the same contracts."""
    model = model_queue.set_index("contract_id")["not_found_flags"].fillna("")
    gold = gold_flags.set_index("contract_id")["not_found_flags"].fillna("").reindex(model.index)
    out = {}
    for flag in FLAGS:
        m, g = model.str.contains(flag, regex=False), gold.str.contains(flag, regex=False)
        out[flag] = {"model_flags": int(m.sum()), "gold_flags": int(g.sum()),
                     "false_flags_clause_is_in_gold": int((m & ~g).sum()),
                     "missed_flags": int((~m & g).sum()),
                     "share_of_model_flags_that_are_false": float((m & ~g).sum() / m.sum()) if m.sum() else None}
    return out


def main() -> None:
    from demo_data import load_contract_texts
    from risk_validation_set import CUAD_JSON, load_gold_spans, read_ids

    ids = read_ids(R.SPLITS_DIR / "train_contracts.txt") + read_ids(R.SPLITS_DIR / "tune_contracts.txt")
    gold = load_gold_spans(CUAD_JSON, ids)[["contract_id", "category", "evidence_text"]]
    lengths = pd.Series({cid: len(t) for cid, t in load_contract_texts(ids).items()})

    sensitivity = weight_sensitivity(gold, ids)
    sensitivity.to_csv(OUTPUT_DIR / "weight_sensitivity_train_tune_gold.csv", index=False)
    summary = {"weight_sensitivity_train_tune_gold": {
                   "contracts": len(ids),
                   "most_influential": sensitivity.sort_values("contracts_changing_priority", ascending=False)
                   .head(5)[["category", "step", "contracts_changing_priority"]].to_dict("records")},
               "length_confound_train_tune_gold": length_confound(gold, ids, lengths)}

    if VALIDATION_QUEUE.exists():   # report only: written by `triage_pipeline.py --all-val`
        _, gold_val_flags, _ = C.gold_clause_scores(["val_contracts.txt"])
        summary["missing_protection_flags_validation"] = flag_errors(pd.read_csv(VALIDATION_QUEUE), gold_val_flags)

    (OUTPUT_DIR / "label_free_checks.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
