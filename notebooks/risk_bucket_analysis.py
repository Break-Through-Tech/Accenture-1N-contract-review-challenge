"""Compare clause risk bucket cutoffs using gold CUAD spans.

Run from the repository root:

    python notebooks/risk_bucket_analysis.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import risk_rules as R

REPO_DIR = Path(__file__).resolve().parent.parent
TRAIN_DATA = REPO_DIR / "data" / "cuad" / "train_separate_questions.json"
SPLITS_DIR = REPO_DIR / "data" / "splits"
OUTPUT_DIR = REPO_DIR / "results" / "risk_rules"
BUCKETS = ("Low", "Medium", "High")
SEMANTIC_CUTOFFS = (2, 3)


def load_gold(data_file: Path, contract_ids: set[str]) -> pd.DataFrame:
    """Gold answer spans for the requested contracts, cleaned exactly like the contract text the model and the rules
    see (``risk_validation_set.load_gold_spans``, also used by #36, #37 and #39).

    Raw CUAD answer text differs from the cleaned text in 1,431 of 7,108 train spans (whitespace, quotes,
    page artifacts), which changed the score of 13 train clauses.
    """
    from risk_validation_set import load_gold_spans
    gold = load_gold_spans(data_file, contract_ids)
    return gold[["contract_id", "category", "evidence_text"]].reset_index(drop=True)


def _split_ids(split: str) -> list[str]:
    """Contract ids exactly as in the split file (some CUAD titles end in a space, so ids aren't stripped)."""
    from risk_validation_set import read_ids
    return read_ids(SPLITS_DIR / f"{split}_contracts.txt")


def _bucket(score: float, cutoffs: tuple[int, int]) -> str:
    return R.risk_bucket(score, *cutoffs)


def _bucket_rows(clauses: pd.DataFrame, split: str, method: str,
                 cutoffs: tuple[int, int]) -> list[dict]:
    scored = clauses.copy()
    scored["bucket"] = scored["score"].map(lambda score: _bucket(score, cutoffs))
    rows = []
    total = len(scored)
    for bucket in BUCKETS:
        group = scored[scored["bucket"] == bucket]
        categories = sorted(group["category"].unique())
        rows.append({
            "split": split,
            "method": method,
            "low_max_score": cutoffs[0],
            "medium_max_score": cutoffs[1],
            "bucket": bucket,
            "clauses": len(group),
            "share": len(group) / total if total else 0.0,
            "category_count": len(categories),
            "categories": " | ".join(categories),
        })
    return rows


def _example_rows(clauses: pd.DataFrame, method: str, cutoffs: tuple[int, int]) -> list[dict]:
    scored = clauses.copy()
    scored["bucket"] = scored["score"].map(lambda score: _bucket(score, cutoffs))
    rows = []
    for bucket in BUCKETS:
        group = scored[scored["bucket"] == bucket].copy()
        if len(group) < 3:
            raise ValueError(f"fewer than three training clauses in {method}/{bucket}")
        bucket_scores = group["score"].astype(float)
        midpoint = (bucket_scores.min() + bucket_scores.max()) / 2
        group["_distance"] = (bucket_scores - midpoint).abs()
        group["_length"] = group["evidence_text"].str.len()
        group["_redacted"] = (group["evidence_text"].str.contains("[***]", regex=False)
                              | group["evidence_text"].str.contains("�", regex=False))
        group = group.sort_values(["_redacted", "_distance", "_length", "category", "contract_id"])
        chosen = []
        seen_categories = set()
        for row in group.itertuples(index=False):
            if row.category not in seen_categories:
                chosen.append(row)
                seen_categories.add(row.category)
            if len(chosen) == 3:
                break
        if len(chosen) < 3:
            chosen.extend(row for row in group.itertuples(index=False)
                          if row not in chosen and len(chosen) < 3)
        for row in chosen:
            rows.append({
                "method": method,
                "bucket": bucket,
                "contract_id": row.contract_id,
                "category": row.category,
                "score": row.score,
                "evidence_text": row.evidence_text,
            })
    return rows


def _plot_score_distribution(distributions: pd.DataFrame, tertile_cutoffs: tuple[int, int],
                             output_file: Path) -> None:
    train = distributions[distributions["split"] == "train"].set_index("score")["clauses"]
    counts = [int(train.get(score, 0)) for score in range(R.MIN_SCORE, R.MAX_SCORE + 1)]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(range(R.MIN_SCORE, R.MAX_SCORE + 1), counts, color="#4c78a8", width=0.72)
    for score, count in zip(range(R.MIN_SCORE, R.MAX_SCORE + 1), counts):
        ax.text(score, count, str(count), ha="center", va="bottom")
    for cutoffs, label, color, style in (
        (SEMANTIC_CUTOFFS, "Semantic (1–2 / 3 / 4–5)", "#f58518", "--"),
        (tertile_cutoffs, "Train nearest tertiles", "#54a24b", ":"),
    ):
        ax.axvline(cutoffs[0] + 0.5, color=color, linestyle=style, label=label)
        ax.axvline(cutoffs[1] + 0.5, color=color, linestyle=style)
    ax.set_xticks(range(R.MIN_SCORE, R.MAX_SCORE + 1))
    ax.set_xlabel("Gold clause score")
    ax.set_ylabel("Number of clauses")
    ax.set_title("Gold clause score distribution — 260-contract train split")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_file, dpi=160)
    plt.close(fig)


def run_analysis(data_file: Path = TRAIN_DATA, output_dir: Path = OUTPUT_DIR) -> tuple[int, int]:
    splits = {name: _split_ids(name) for name in ("train", "tune", "val")}
    all_ids = set().union(*(set(ids) for ids in splits.values()))
    gold = load_gold(data_file, all_ids)
    scored_splits = {}
    for split, ids in splits.items():
        evidence = gold[gold["contract_id"].isin(ids)]
        clauses, _contracts = R.score_contracts(evidence, contract_ids=ids)
        scored_splits[split] = clauses[clauses["weight"] > 0].reset_index(drop=True)

    train_scores = scored_splits["train"]["score"].tolist()
    tertile_cutoffs = R.nearest_tertile_cutoffs(train_scores)
    methods = {
        "semantic": SEMANTIC_CUTOFFS,
        "nearest_tertiles": tertile_cutoffs,
    }

    distribution_rows = []
    comparison_rows = []
    for split, clauses in scored_splits.items():
        for score in range(R.MIN_SCORE, R.MAX_SCORE + 1):
            distribution_rows.append({
                "split": split,
                "score": score,
                "clauses": int((clauses["score"] == score).sum()),
            })
        for method, cutoffs in methods.items():
            comparison_rows.extend(_bucket_rows(clauses, split, method, cutoffs))

    output_dir.mkdir(parents=True, exist_ok=True)
    distribution = pd.DataFrame(distribution_rows)
    comparison = pd.DataFrame(comparison_rows)
    example_methods = methods.items()
    if methods["semantic"] == methods["nearest_tertiles"]:
        example_methods = (("semantic", methods["semantic"]),)
    examples = pd.DataFrame([
        row for method, cutoffs in example_methods
        for row in _example_rows(scored_splits["train"], method, cutoffs)
    ])
    distribution.to_csv(output_dir / "bucket_score_distribution.csv", index=False)
    comparison.to_csv(output_dir / "bucket_comparison.csv", index=False)
    examples.to_csv(output_dir / "bucket_examples.csv", index=False)
    _plot_score_distribution(distribution, tertile_cutoffs, output_dir / "score_distribution.png")

    print(f"260-train nearest-tertile cutoffs: Low <= {tertile_cutoffs[0]}, "
          f"Medium <= {tertile_cutoffs[1]}, otherwise High")
    print(comparison[comparison["split"] == "train"][
        ["method", "bucket", "clauses", "share", "category_count"]
    ].to_string(index=False))
    print(f"Analysis outputs: {output_dir}")
    return tertile_cutoffs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", type=Path, default=TRAIN_DATA)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    run_analysis(args.data_file, args.output_dir)


if __name__ == "__main__":
    main()
