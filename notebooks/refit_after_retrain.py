"""Refit every cut-off from the current tune probabilities, with the rules already decided (docs/retrain_plan.md).

    python notebooks/refit_after_retrain.py --check   # rebuild from the saved probabilities; must equal the file
    python notebooks/refit_after_retrain.py           # after retraining: write the refitted cut-offs

Three columns of results/error_analysis/selected_thresholds.csv, all fitted on the 66 tune contracts with the
ensemble (mean of the two runs):

- threshold_ensemble_top2_chunk_f1: best chunk-level F1 on the 0.01-0.95 grid, 0.5 without tune positives
  (error_analysis.ipynb, pick_thresholds); decides which chunks give evidence.
- threshold_ensemble_top2_round1: contract-level best F1, shared median below 3 positive contracts (round 1).
- threshold_ensemble_top2: round 2, contract-level best F2 for the 13 risk-scored categories, round 1 elsewhere
  and for Cap On Liability; decides whether a contract has a clause.

Nothing is chosen here: no candidate rules are compared, and validation and test aren't read.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import classifier_experiment as X
import contract_level_eval as E
import cutoff_round2 as C2

GRID = np.round(np.arange(0.01, 0.96, 0.01), 2)
NO_POSITIVES = 0.5
CHUNK, ROUND1, FINAL = "threshold_ensemble_top2_chunk_f1", "threshold_ensemble_top2_round1", "threshold_ensemble_top2"


def chunk_cutoffs(probs: pd.DataFrame, chunk_labels: pd.DataFrame, categories) -> np.ndarray:
    """error_analysis.ipynb's pick_thresholds with beta = 1: first grid value with the best chunk-level F1."""
    y = (chunk_labels[chunk_labels["chunk_id"].isin(probs["chunk_id"])]
         .pivot_table(index="chunk_id", columns="category", values="label", aggfunc="max", fill_value=0)
         .reindex(index=probs["chunk_id"], columns=categories).fillna(0).to_numpy().astype(bool))
    out = np.full(len(categories), NO_POSITIVES)
    for j, _ in enumerate(categories):
        n_pos = y[:, j].sum()
        if n_pos == 0:
            continue
        pred = probs[categories[j]].to_numpy()[:, None] >= GRID
        tp = (pred & y[:, j, None]).sum(0)
        fp, fn = pred.sum(0) - tp, n_pos - tp
        out[j] = GRID[int(np.argmax(2 * tp / np.maximum(2 * tp + fn + fp, 1)))]
    return out


def to_prob(z: np.ndarray) -> np.ndarray:
    return np.floor(1 / (1 + np.exp(-z)) * 1e6) / 1e6       # round down: the contract that set a cut-off reaches it


def refit() -> pd.DataFrame:
    chunk_labels = pd.read_parquet(E.PROCESSED / "chunk_labels_df.parquet")
    probs = E.ensemble_probs("tune")
    categories = [c for c in probs.columns if c not in ("chunk_id", "contract_id")]
    tune = X.Split(probs, probs, chunk_labels, categories)     # no TF-IDF blend (w = 0), so its input is unused
    rows = np.arange(len(tune.contracts))
    risk = [categories.index(c) for c in E.RISK_CATEGORIES]
    round1 = to_prob(X.fit_cutoffs(tune, 0.0, "contract_best_f1", rows))
    final = to_prob(C2.fit(tune, "f2_risk", rows, risk))
    for c in C2.KEEP_ROUND1:
        final[categories.index(c)] = round1[categories.index(c)]
    return pd.DataFrame({"category": categories, CHUNK: chunk_cutoffs(probs, chunk_labels, categories),
                         ROUND1: round1, FINAL: final})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare with the current file instead of writing")
    args = parser.parse_args()
    new = refit().set_index("category")
    table = pd.read_csv(E.THRESHOLDS).set_index("category")
    if args.check:
        for col in (CHUNK, ROUND1, FINAL):
            diff = (new[col] - table.loc[new.index, col]).abs()
            print(f"{col}: max difference {diff.max():.2e} ({int((diff > 1e-6).sum())} categories differ)")
        return
    for col in (CHUNK, ROUND1, FINAL):
        table[col] = new[col]
    table.reset_index()[["category", FINAL, ROUND1, CHUNK, "threshold_tfidf_baseline"]].to_csv(E.THRESHOLDS, index=False)
    print(f"wrote refitted cut-offs for {len(table)} categories to {E.THRESHOLDS}")


if __name__ == "__main__":
    main()
