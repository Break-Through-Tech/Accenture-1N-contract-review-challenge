"""False-positive review sheet for the weakest clause categories, on **tune** only.

Question: when the classifier flags a contract for a category CUAD says it doesn't have, what is the passage?

- a **related clause type** (the model confuses neighbouring categories),
- the **clause itself**, missed by the CUAD labellers (label noise), or
- **unrelated** text?

Fixed before any passage was read:

- categories: tune contract-level AP below 0.80 (``results/contract_level_eval/per_category_tune.csv``);
- per category, up to ``PER_CATEGORY`` false-positive contracts (flagged at the tune cut-off but without a gold
  span), highest probability first; the passage is the contract's highest-probability chunk, shown as its
  cue-matched sentences (or the longest sentence) from ``evidence_span_extraction``;
- the key also records which *other* categories CUAD labels in that chunk, so "related clause" can be checked
  against the gold labels as well as against the reader.

Run from the repository root:

    python notebooks/fp_review.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import contract_level_eval as E
import evidence_span_extraction as X

REPO_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_DIR / "results" / "fp_review"
CUAD_JSON = REPO_DIR / "data" / "cuad" / "train_separate_questions.json"
MAX_AP = 0.80
PER_CATEGORY = 6
MAX_CHARS = 900


def cuad_definitions() -> dict[str, str]:
    """CUAD's own one-line description of each category (the "Details:" part of its question)."""
    import json
    raw = json.loads(CUAD_JSON.read_text(encoding="utf-8"))
    out = {}
    for qa in raw["data"][0]["paragraphs"][0]["qas"]:
        q = qa["question"]
        category = q.split('related to "', 1)[1].split('"', 1)[0]
        out[category] = q.split("Details:", 1)[1].strip() if "Details:" in q else ""
    return out


def excerpt(chunk_text: str, chunk_start: int, category: str, contract_text: str) -> str:
    hits = X.extract_evidence(chunk_text, chunk_start, category, contract_text, approach="scored")
    text = " … ".join(" ".join(h["evidence_text"].split()) for h in hits)
    return text if len(text) <= MAX_CHARS else text[:MAX_CHARS].rsplit(" ", 1)[0] + " [...]"


def build(per_category: int = PER_CATEGORY) -> tuple[pd.DataFrame, pd.DataFrame]:
    weak = pd.read_csv(E.OUTPUT_DIR / "per_category_tune.csv")
    weak = weak.loc[weak["ap"] < MAX_AP, "category"].tolist()
    probs = E.ensemble_probs("tune")
    chunk_labels = pd.read_parquet(E.PROCESSED / "chunk_labels_df.parquet")
    thresholds = pd.read_csv(E.THRESHOLDS).set_index("category")["threshold_ensemble_top2"]
    score, labels, flagged = E.to_contracts(probs, chunk_labels, thresholds)
    chunks = pd.read_parquet(E.PROCESSED / "chunks_df.parquet").set_index("chunk_id")
    texts = pd.read_parquet(E.PROCESSED / "contracts_df.parquet").set_index("contract_id")["text"]
    gold = chunk_labels[chunk_labels["label"] == 1].groupby("chunk_id")["category"].agg(lambda s: "; ".join(sorted(s)))

    rows = []
    for category in sorted(weak):
        fp = score.index[flagged[category] & ~labels[category]]
        for contract in score.loc[fp, category].sort_values(ascending=False).index[:per_category]:
            mine = probs[probs["contract_id"] == contract]
            chunk_id = mine.loc[mine[category].idxmax(), "chunk_id"]
            c = chunks.loc[chunk_id]
            rows.append({"category": category, "contract_id": contract, "chunk_id": chunk_id,
                         "prob": round(float(score.loc[contract, category]), 3),
                         "cutoff": float(thresholds[category]),
                         "gold_categories_in_chunk": gold.get(chunk_id, ""),
                         "passage": excerpt(c["chunk_text"], int(c["chunk_start"]), category, texts[contract])})
    table = pd.DataFrame(rows).sample(frac=1, random_state=0).reset_index(drop=True)   # mixed order for reading
    table.insert(0, "id", [f"F{i:03d}" for i in range(1, len(table) + 1)])
    return table, pd.Series(cuad_definitions()).rename("definition").rename_axis("category").reset_index()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table, definitions = build()
    table[["id", "category", "passage"]].to_csv(OUTPUT_DIR / "fp_sheet.csv", index=False)
    table.drop(columns="passage").to_csv(OUTPUT_DIR / "fp_key.csv", index=False)
    definitions[definitions["category"].isin(table["category"])].to_csv(OUTPUT_DIR / "definitions.csv", index=False)
    related = table["gold_categories_in_chunk"].ne("")
    print(f"{len(table)} false positives from {table['category'].nunique()} categories; "
          f"{related.sum()} have another gold category in the same chunk")
    print(table.groupby("category").size().to_string())


if __name__ == "__main__":
    main()
