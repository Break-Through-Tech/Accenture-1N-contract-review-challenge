"""Data for the Streamlit contract-review demo (issue #46). Plain pandas, no Streamlit, so it can be tested.

Everything comes from files already in the repo, so the demo needs no GPU and no model weights:

- model output: results/evidence_span_extraction/regex/predictions.csv (#32). Clauses the ModernBERT ensemble
  (ensemble_top2, per-category cutoffs picked on tune) found in the 82 validation contracts, with regex-picked
  evidence sentences and character offsets into the cleaned contract text.
- risk: clause_confidence.score_with_confidence scores those clauses with risk_rules (#33), adds the "Not found -
  check" flags and a confidence per clause; a clause whose only evidence is #32's fallback sentence is
  "unconfirmed" and that sentence is neither scored nor shown. contract_scoring.triage (#39) gives each contract
  its risk points and review priority.
- contract text and the CUAD expert labels: data/cuad/train_separate_questions.json, cleaned with cuad_cleaning
  exactly as in training, so the evidence offsets line up.

Validation contracts only; test.json is reserved for the final evaluation.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd

import clause_confidence as CC
import contract_scoring as C
import risk_rules as R
from cuad_cleaning import clean_text_with_map
from risk_validation_set import CUAD_JSON, VAL_IDS, load_gold_spans, read_ids

REPO_DIR = Path(__file__).resolve().parent.parent
PREDICTIONS = REPO_DIR / "results" / "evidence_span_extraction" / "regex" / "predictions.csv"
PREDICTION_COLUMNS = ["contract_id", "category", "prob", "evidence_text", "start", "end", "method", "chunk_ids"]
FALLBACK_METHOD = "longest_sentence_fallback"
CONTEXT_CHARS = 300       # contract text shown either side of a highlighted evidence span
BUCKETS = ("High", "Medium", "Low")   # risk_rules.risk_bucket labels (cutoffs from #34), most serious first


def load_predictions(path: Path = PREDICTIONS) -> pd.DataFrame:
    pred = pd.read_csv(path)
    assert list(pred.columns) == PREDICTION_COLUMNS, f"unexpected columns in {path.name}: {list(pred.columns)}"
    unknown = set(pred["category"]) - R.ALL_CATEGORIES
    assert not unknown, f"unknown categories in predictions: {sorted(unknown)}"
    assert pred["prob"].between(0, 1).all(), "probabilities outside 0-1"
    return pred


def load_contract_texts(contract_ids, json_path: Path = CUAD_JSON) -> dict[str, str]:
    """Cleaned text of each contract, the text the evidence offsets point into."""
    wanted = set(contract_ids)
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    texts = {}
    for doc in raw["data"]:
        if doc["title"] in wanted:
            assert len(doc["paragraphs"]) == 1, f"{doc['title']}: expected one paragraph per contract"
            texts[doc["title"]] = clean_text_with_map(doc["paragraphs"][0]["context"])[0]
    missing = wanted - set(texts)
    assert not missing, f"{len(missing)} contracts not in {json_path.name}"
    return texts


def check_offsets(pred: pd.DataFrame, texts: dict[str, str]) -> None:
    """Every evidence span must sit exactly where its offsets say, or highlighting would point at the wrong text."""
    bad = [r.Index for r in pred.itertuples() if texts[r.contract_id][r.start:r.end] != r.evidence_text]
    assert not bad, f"{len(bad)} evidence spans don't match the contract text at their offsets, e.g. rows {bad[:5]}"


def load_gold_categories(contract_ids) -> pd.DataFrame:
    """CUAD expert labels: one row per (contract_id, category) that has at least one gold span."""
    gold = load_gold_spans(CUAD_JSON, contract_ids)
    return gold[["contract_id", "category"]].drop_duplicates().reset_index(drop=True)


def add_buckets(clause_scores: pd.DataFrame) -> pd.DataFrame:
    """Low/Medium/High per risk-scored clause (risk_rules.risk_bucket, #34); None for Cap On Liability (flag only)."""
    out = clause_scores.copy()
    out["bucket"] = [R.risk_bucket(s) if w > 0 else None for s, w in zip(out["score"], out["weight"])]
    return out


def review_queue(clause_scores: pd.DataFrame, contract_flags: pd.DataFrame) -> pd.DataFrame:
    """Review order and priority from the contract-level triage score (#39, ``contract_scoring.triage``).

    ``clause_scores`` must already have the ``bucket`` column from ``add_buckets``.
    """
    table = C.triage(clause_scores, contract_flags)
    scored = clause_scores[clause_scores["weight"] > 0]
    unconfirmed = scored[~scored["confirmed"]].groupby("contract_id").size()
    queue = table.rename(columns={"n_high": "n_high_clauses", "n_missing": "n_not_found_flags"})
    queue["n_unconfirmed"] = queue["contract_id"].map(unconfirmed).fillna(0).astype(int)
    queue["highest_bucket"] = [R.risk_bucket(s) if s > 0 else "None found" for s in queue["max_score"]]
    return queue[["rank", "contract_id", "priority", "priority_reason", "risk_points", "highest_bucket", "max_score",
                  "n_high_clauses", "n_risk_clauses", "n_unconfirmed", "top_category", "n_not_found_flags",
                  "not_found_flags"]]


def other_clauses(spans: pd.DataFrame) -> pd.DataFrame:
    """Found categories that aren't risk-scored, for one contract: confidence and the first confirmed evidence."""
    other = spans[~spans["category"].isin(set(R.RULES) | {R.CAP})]
    rows = []
    for s in CC.clause_status(other).itertuples(index=False):
        mine = other[(other["category"] == s.category) & (other["method"] != FALLBACK_METHOD)]
        conf = CC.confidence(s.confirmed, s.prob)
        rows.append({"category": s.category, "confidence": conf,
                     "confidence_label": CC.confidence_label(conf),
                     "evidence": mine["evidence_text"].iloc[0] if len(mine) else "None found (unconfirmed)"})
    return pd.DataFrame(rows, columns=["category", "confidence", "confidence_label", "evidence"])


def category_status(contract_id: str, pred: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    """For one contract, how the model's found categories compare with the CUAD expert labels."""
    found = set(pred.loc[pred["contract_id"] == contract_id, "category"])
    labelled = set(gold.loc[gold["contract_id"] == contract_id, "category"])
    rows = []
    for category in sorted(found | labelled):
        if category in found and category in labelled:
            status = "Found, matches CUAD label"
        elif category in found:
            status = "Found, not in CUAD labels (possible false alarm)"
        else:
            status = "Missed (in CUAD labels, not found by the model)"
        rows.append({"category": category, "status": status,
                     "risk_scored": category in R.RULES or category == R.CAP})
    return pd.DataFrame(rows, columns=["category", "status", "risk_scored"])


def highlight_html(text: str, spans: list[tuple[int, int]], context: int = CONTEXT_CHARS, mark: bool = True) -> str:
    """Escaped HTML of the contract text around ``spans`` (start, end), with each span in a <mark>.

    ``mark=False`` shows the same excerpt without highlighting (used for passages that aren't evidence).

    Overlapping or nearby spans share one excerpt; gaps between excerpts are shown as an ellipsis.
    """
    assert spans, "nothing to highlight"
    spans = sorted(spans)
    for start, end in spans:
        assert 0 <= start < end <= len(text), f"span {(start, end)} outside the text"
    windows = []
    for start, end in spans:
        lo, hi = max(0, start - context), min(len(text), end + context)
        if windows and lo <= windows[-1][1]:
            windows[-1][1] = max(windows[-1][1], hi)
            windows[-1][2].append((start, end))
        else:
            windows.append([lo, hi, [(start, end)]])

    def esc(s: str) -> str:
        return html.escape(s).replace("\n", "<br>")

    parts = []
    for lo, hi, marks in windows:
        piece, cursor = ["…" if lo > 0 else ""], lo
        for start, end in marks:
            start = max(start, cursor)
            if end <= cursor:
                continue
            piece.append(esc(text[cursor:start]))
            piece.append(f'<mark style="background-color: rgba(255, 196, 0, 0.45); color: inherit; '
                         f'padding: 0 2px; border-radius: 3px;">{esc(text[start:end])}</mark>' if mark
                         else esc(text[start:end]))
            cursor = end
        piece.append(esc(text[cursor:hi]))
        piece.append("…" if hi < len(text) else "")
        parts.append("".join(piece))
    return '<div style="line-height: 1.6;">' + '<hr style="opacity: 0.3;">'.join(parts) + "</div>"


def load_demo_data():
    """Everything the app needs: (pred, texts, clause_scores, contract_flags, queue, gold)."""
    ids = read_ids(VAL_IDS)
    pred = load_predictions()
    assert set(pred["contract_id"]) <= set(ids), "predictions include contracts outside the validation split"
    texts = load_contract_texts(ids)
    check_offsets(pred, texts)
    clause_scores, contract_flags = CC.score_with_confidence(pred, ids, texts=texts)
    clause_scores = add_buckets(clause_scores)
    queue = review_queue(clause_scores, contract_flags)
    gold = load_gold_categories(ids)
    return pred, texts, clause_scores, contract_flags, queue, gold
