"""Contract-level evaluation of the clause classifier, and a check for duplicate contracts across splits.

Triage asks "does this contract contain clause X?", not "is clause X in this 750-token chunk?". Chunk-level
scores double-count clauses that sit in two overlapping chunks and reward getting the chunk right, which the
triage doesn't need. Here, for each category:

- a contract **has** the clause if any of its chunks is labelled positive (a gold CUAD span overlaps it);
- the contract's **score** is its highest chunk probability (``ensemble_top2``, the model the pipeline uses);
- it is **flagged** if any chunk reaches the category's cut-off chosen on tune
  (``results/error_analysis/selected_thresholds.csv``), exactly as the pipeline flags it.

Reported per category: positive contracts, base rate, AP, AP lift over the base rate, and precision and recall
of the flags. Macro averages use categories with at least one positive contract; 95% intervals resample
contracts. This is reporting only: nothing is chosen from these numbers.

Duplicates: CUAD files some agreements twice under different names. A tune or validation contract whose text
is identical or near-identical (TF-IDF cosine >= 0.9) to a training contract is listed, and validation is also
reported without them.

Run from the repository root (no GPU needed; uses saved probabilities):

    python notebooks/contract_level_eval.py      # about 20 minutes on a laptop (the bootstrap)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import risk_rules as R

REPO_DIR = Path(__file__).resolve().parent.parent
PROCESSED = REPO_DIR / "data" / "processed"
SPLITS = REPO_DIR / "data" / "splits"
RUNS = ("modernbert_v2_biasinit", "modernbert_v1_6ep")              # ensemble_top2 = mean of these two
THRESHOLDS = REPO_DIR / "results" / "error_analysis" / "selected_thresholds.csv"
OUTPUT_DIR = REPO_DIR / "results" / "contract_level_eval"
DUPLICATE_COSINE = 0.9
N_BOOTSTRAP, SEED = 1000, 0
RISK_CATEGORIES = sorted(R.RULES) + ["Cap On Liability"]


def read_ids(name: str) -> list[str]:
    return [x for x in (SPLITS / f"{name}_contracts.txt").read_text(encoding="utf-8").splitlines() if x.strip()]


def ensemble_probs(split: str) -> pd.DataFrame:
    """Chunk probabilities of ensemble_top2: one row per chunk (chunk_id, contract_id, one column per category)."""
    runs = [pd.read_parquet(REPO_DIR / "results" / r / f"{split}_probs.parquet").set_index(["chunk_id", "contract_id"])
            for r in RUNS]
    assert all(r.index.equals(runs[0].index) and list(r.columns) == list(runs[0].columns) for r in runs)
    return (sum(runs) / len(runs)).reset_index()


def to_contracts(chunk_probs: pd.DataFrame, chunk_labels: pd.DataFrame, thresholds: pd.Series):
    """Per contract and category: max probability, true label (any positive chunk), flag (any chunk >= cut-off)."""
    categories = [c for c in chunk_probs.columns if c not in ("chunk_id", "contract_id")]
    score = chunk_probs.groupby("contract_id")[categories].max()
    flagged = (chunk_probs[categories] >= thresholds.reindex(categories).to_numpy()).groupby(
        chunk_probs["contract_id"]).any()
    labels = (chunk_labels[chunk_labels["chunk_id"].isin(chunk_probs["chunk_id"])]
              .pivot_table(index="contract_id", columns="category", values="label", aggfunc="max", fill_value=0))
    labels = labels.reindex(index=score.index, columns=categories, fill_value=0).astype(bool)
    return score, labels, flagged.reindex(score.index)


def per_category(score: pd.DataFrame, labels: pd.DataFrame, flagged: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in score.columns:
        y, s, f = labels[c].to_numpy(), score[c].to_numpy(), flagged[c].to_numpy()
        n_pos = int(y.sum())
        ap = float(average_precision_score(y, s)) if n_pos else np.nan
        rows.append({"category": c, "contracts": len(y), "positive_contracts": n_pos, "base_rate": n_pos / len(y),
                     "ap": ap, "ap_lift": ap - n_pos / len(y) if n_pos else np.nan,
                     "flagged": int(f.sum()), "precision": float((f & y).sum() / f.sum()) if f.sum() else np.nan,
                     "recall": float((f & y).sum() / n_pos) if n_pos else np.nan,
                     "risk_scored": c in RISK_CATEGORIES})
    return pd.DataFrame(rows)


def summary_stats(score, labels, flagged, idx=None) -> dict:
    """Macro AP / lift / recall over categories with a positive contract, and micro precision / recall of flags."""
    if idx is not None:
        score, labels, flagged = score.iloc[idx], labels.iloc[idx], flagged.iloc[idx]
    table = per_category(score, labels, flagged)
    has = table["positive_contracts"] > 0
    risk = has & table["risk_scored"]
    y, f = labels.to_numpy(), flagged.to_numpy()
    return {"macro_ap": float(table.loc[has, "ap"].mean()), "macro_ap_lift": float(table.loc[has, "ap_lift"].mean()),
            "macro_recall": float(table.loc[has, "recall"].mean()),
            "risk_macro_ap": float(table.loc[risk, "ap"].mean()), "risk_macro_recall": float(table.loc[risk, "recall"].mean()),
            "micro_precision": float((f & y).sum() / f.sum()), "micro_recall": float((f & y).sum() / y.sum()),
            "categories_with_positives": int(has.sum())}


def bootstrap(score, labels, flagged, reps: int = N_BOOTSTRAP, seed: int = SEED) -> dict:
    """Point values and 95% intervals, resampling contracts."""
    rng = np.random.default_rng(seed)
    point = summary_stats(score, labels, flagged)
    draws = [summary_stats(score, labels, flagged, rng.integers(0, len(score), len(score))) for _ in range(reps)]
    out = {}
    for k, v in point.items():
        if k == "categories_with_positives":
            out[k] = v
            continue
        vals = np.array([d[k] for d in draws], float)
        out[k] = {"value": v, "ci95": [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]}
    return out


def cross_split_duplicates(texts: pd.Series, train_ids, other_ids, min_cosine: float = DUPLICATE_COSINE) -> pd.DataFrame:
    """Contracts in ``other_ids`` whose text is identical or near-identical to a training contract."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    train_ids, other_ids = list(train_ids), list(other_ids)
    matrix = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit_transform(
        texts.reindex(train_ids + other_ids).fillna(""))
    sims = cosine_similarity(matrix[len(train_ids):], matrix[:len(train_ids)])
    rows = []
    for i, cid in enumerate(other_ids):
        j = int(sims[i].argmax())
        if sims[i, j] >= min_cosine:
            rows.append({"contract_id": cid, "train_match": train_ids[j], "cosine": round(float(sims[i, j]), 3),
                         "identical_text": texts[cid] == texts[train_ids[j]]})
    return pd.DataFrame(rows, columns=["contract_id", "train_match", "cosine", "identical_text"])


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    chunk_labels = pd.read_parquet(PROCESSED / "chunk_labels_df.parquet")
    thresholds = pd.read_csv(THRESHOLDS).set_index("category")["threshold_ensemble_top2"]
    texts = pd.read_parquet(PROCESSED / "contracts_df.parquet").set_index("contract_id")["text"]
    train = read_ids("train")

    summary, dup_tables = {}, []
    for split in ("tune", "val"):
        score, labels, flagged = to_contracts(ensemble_probs(split), chunk_labels, thresholds)
        assert set(score.index) == set(read_ids(split)), f"{split}: probabilities don't cover the split"
        per_category(score, labels, flagged).sort_values("ap", ascending=False).to_csv(
            OUTPUT_DIR / f"per_category_{split}.csv", index=False)
        summary[split] = bootstrap(score, labels, flagged)
        dups = cross_split_duplicates(texts, train, score.index).assign(split=split)
        dup_tables.append(dups)
        if split == "val" and len(dups):
            keep = ~score.index.isin(dups["contract_id"])
            summary["val_without_train_duplicates"] = {
                "contracts_removed": dups["contract_id"].tolist(),
                **bootstrap(score[keep], labels[keep], flagged[keep])}
    pd.concat(dup_tables).to_csv(OUTPUT_DIR / "cross_split_duplicates.csv", index=False)
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
