"""One command from a raw contract to a triage report (issue #40).

Stages, each imported from the module that owns it (nothing re-implemented):

    raw text -> cuad_cleaning + chunking_util (via predict.chunk_contract)  clean and chunk as in training
             -> predict (#31)                       ModernBERT ensemble_top2 probabilities, tuned cutoffs
             -> evidence_span_extraction (#32)      evidence sentences inside each flagged chunk
             -> risk_rules (#33, #34)               clause scores, reasons, buckets, "Not found" flags
                via clause_confidence               confidence per clause; fallback sentences not scored
             -> contract_scoring (#39)              risk points, review priority, Markdown report

Loud checks between stages: no chunk over 768 model tokens, all 41 categories scored with probabilities in
[0, 1], and every evidence span inside the contract text at its offsets.

Two ways to get the model's probabilities:

- **live** (any contract): runs the model through ``predict.predict_contract``. Needs the weights from
  Albert's Google Drive (``cuad_finetune/runs/``) and a torch/transformers install that can load them.
  See ``docs/triage_pipeline.md``.
- **saved** (the 82 validation contracts only): reads the saved ensemble probabilities in
  ``results/<run>/val_probs.parquet``, so it runs on a laptop with no weights or GPU.

Examples, from the repository root or from ``notebooks/``:

    python notebooks/triage_pipeline.py --contract-id "<validation contract id>"      # saved probabilities
    python notebooks/triage_pipeline.py --text-file my_contract.txt --model-root PATH  # live model

Outputs go to ``results/triage_pipeline/<contract>/``: ``report.md``, ``clauses.csv`` (scored clauses) and
``evidence.csv`` (every flagged category with its evidence offsets).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import contract_scoring as C
import risk_rules as R
from clause_confidence import score_with_confidence
from cuad_cleaning import clean_text_with_map
from evidence_span_extraction import (extract_evidence, load_cutoffs, load_ensemble_probs, mark_predicted,
                                      merge_overlapping_hits)

REPO_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_DIR / "results"
OUTPUT_DIR = RESULTS_DIR / "triage_pipeline"
CUAD_JSON = REPO_DIR / "data" / "cuad" / "train_separate_questions.json"
VAL_IDS = REPO_DIR / "data" / "splits" / "val_contracts.txt"
N_CATEGORIES = 41
EVIDENCE_COLUMNS = ["contract_id", "category", "prob", "evidence_text", "start", "end", "method", "chunk_ids"]


# --------------------------------------------------------------------------- inputs

def load_cuad_contract(contract_id: str, json_path: Path = CUAD_JSON) -> str:
    """Raw text of one CUAD contract from the repo's training JSON (test.json is never read)."""
    for doc in json.loads(json_path.read_text(encoding="utf-8"))["data"]:
        if doc["title"] == contract_id:
            assert len(doc["paragraphs"]) == 1, f"{contract_id}: expected one paragraph"
            return doc["paragraphs"][0]["context"]
    raise KeyError(f"{contract_id!r} is not in {json_path.name}")


def validation_ids() -> list[str]:
    ids = [x for x in VAL_IDS.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(ids) == 82 and len(set(ids)) == 82, "expected 82 unique validation contracts"
    return ids


# --------------------------------------------------------------------------- stages

def chunk(raw_text: str, contract_id: str) -> pd.DataFrame:
    """Clean + chunk exactly as training did, then check no chunk would be truncated by the model."""
    from chunking_util import MAX_LENGTH, check_no_truncation, load_tokenizer
    from predict import chunk_contract
    chunks = chunk_contract(raw_text, contract_id)
    with contextlib.redirect_stdout(io.StringIO()):   # the check prints a summary meant for whole-corpus runs
        tokens = check_no_truncation(chunks, load_tokenizer())
    assert tokens.max() <= MAX_LENGTH, f"{contract_id}: a chunk has {tokens.max()} tokens (limit {MAX_LENGTH})"
    return chunks


@lru_cache(maxsize=2)
def _saved_ensemble(results_dir: Path) -> pd.DataFrame:
    return load_ensemble_probs(results_dir)


def saved_probabilities(chunks: pd.DataFrame, results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Per-(chunk, category) rows from the saved ensemble_top2 validation probabilities (no model needed).

    Same averaging and cutoffs as evidence_span_extraction.run, so the output matches #32's predictions.csv.
    Fails if the saved chunk ids differ from the fresh chunking, which would mean the chunker changed.
    """
    contract_id = chunks["contract_id"].iloc[0]
    probs = _saved_ensemble(results_dir)
    probs = probs[probs["contract_id"] == contract_id].set_index("chunk_id")
    assert len(probs), f"{contract_id}: no saved probabilities (saved mode covers the 82 validation contracts only)"
    assert set(probs.index) == set(chunks["chunk_id"]), (
        f"{contract_id}: saved chunk ids differ from re-chunking the text; was the chunker changed?")
    categories = [c for c in probs.columns if c != "contract_id"]
    thresholds = pd.read_csv(results_dir / "error_analysis" / "selected_thresholds.csv").set_index("category")
    cutoffs = thresholds["threshold_ensemble_top2"].astype(float)
    assert set(cutoffs.index) == set(categories), "thresholds and probabilities name different categories"
    long = probs[categories].reset_index().melt(id_vars="chunk_id", var_name="category", value_name="prob")
    long["threshold"] = long["category"].map(cutoffs)
    long["predicted"] = long["prob"] >= long["threshold"]
    return chunks.drop(columns="chunk_text").merge(long, on="chunk_id", validate="one_to_many")


def live_probabilities(raw_text: str, contract_id: str, chunks: pd.DataFrame, **predict_kwargs) -> pd.DataFrame:
    """Per-(chunk, category) rows from the fine-tuned models (predict.predict_contract, #31)."""
    from predict import predict_contract
    pred = predict_contract(raw_text, contract_id=contract_id, **predict_kwargs)
    assert set(pred["chunk_id"]) == set(chunks["chunk_id"]), "predict.py chunked the contract differently"
    return pred


def check_probabilities(pred: pd.DataFrame, chunks: pd.DataFrame) -> None:
    per_chunk = pred.groupby("chunk_id")["category"].nunique()
    assert set(per_chunk.index) == set(chunks["chunk_id"]), "some chunks were not scored"
    assert (per_chunk == N_CATEGORIES).all(), f"not every chunk has all {N_CATEGORIES} categories scored"
    assert set(pred["category"]) == R.ALL_CATEGORIES, "scored categories differ from the 41 the rules know"
    assert pred["prob"].between(0, 1).all() and pred["prob"].notna().all(), "probabilities outside [0, 1]"


def find_evidence(pred: pd.DataFrame, chunks: pd.DataFrame, clean_text: str) -> pd.DataFrame:
    """Evidence sentences for every flagged (chunk, category), merged per category (#32's functions).

    Which chunks count is decided here, the same way for saved and live probabilities: see ``mark_predicted``.
    """
    texts = chunks.set_index("chunk_id")
    rows = []
    pred = pred.assign(predicted=mark_predicted(pred, load_cutoffs(RESULTS_DIR)))
    for hit in pred[pred["predicted"]].itertuples(index=False):
        chunk_row = texts.loc[hit.chunk_id]
        for ev in extract_evidence(chunk_row["chunk_text"], int(chunk_row["chunk_start"]), hit.category, clean_text):
            rows.append({"contract_id": hit.contract_id, "category": hit.category, "prob": float(hit.prob),
                         **ev, "chunk_ids": [hit.chunk_id]})
    contract_id = chunks["contract_id"].iloc[0]
    evidence = merge_overlapping_hits(pd.DataFrame(rows, columns=EVIDENCE_COLUMNS), {contract_id: clean_text})
    for e in evidence.itertuples(index=False):
        assert 0 <= e.start < e.end <= len(clean_text), f"{e.category}: evidence offsets outside the text"
        assert clean_text[e.start:e.end] == e.evidence_text, f"{e.category}: evidence text doesn't match its offsets"
    return evidence


def run_contract(raw_text: str, contract_id: str, mode: str = "saved", **predict_kwargs) -> dict:
    """Every stage for one contract. Returns the intermediate tables and the Markdown report."""
    assert mode in ("saved", "live"), f"unknown mode {mode!r}"
    clean_text = clean_text_with_map(raw_text)[0]
    chunks = chunk(raw_text, contract_id)
    if mode == "saved":
        pred = saved_probabilities(chunks)
    else:
        pred = live_probabilities(raw_text, contract_id, chunks, **predict_kwargs)
    check_probabilities(pred, chunks)
    evidence = find_evidence(pred, chunks, clean_text)
    clause_scores, contract_flags = score_with_confidence(evidence, [contract_id], texts={contract_id: clean_text})
    table = C.triage(clause_scores, contract_flags)
    row = table.set_index("contract_id").loc[contract_id]
    source = ("saved ModernBERT ensemble_top2 probabilities" if mode == "saved"
              else "ModernBERT ensemble_top2, run live") + " with regex evidence sentences"
    report = C.render_report(contract_id, row, clause_scores, set(evidence["category"]), source)
    return {"chunks": chunks, "pred": pred, "evidence": evidence, "clause_scores": clause_scores,
            "contract": table, "report": report}


def save_outputs(result: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.md").write_text(result["report"], encoding="utf-8")
    result["clause_scores"].to_csv(out_dir / "clauses.csv", index=False)
    evidence = result["evidence"].copy()
    evidence["chunk_ids"] = evidence["chunk_ids"].map(";".join)
    evidence.to_csv(out_dir / "evidence.csv", index=False)


def matches_saved_evidence(evidence: pd.DataFrame, reference: pd.DataFrame) -> bool:
    """True when ``evidence`` equals #32's saved predictions for the same contract (same rows, offsets, probs)."""
    cols = ["category", "start", "end", "method", "evidence_text"]
    ours = evidence.assign(chunk_ids=evidence["chunk_ids"].map(";".join)).sort_values(["category", "start"])
    ref = reference.sort_values(["category", "start"])
    if len(ours) != len(ref):
        return False
    return bool((ours[cols + ["chunk_ids"]].to_numpy() == ref[cols + ["chunk_ids"]].to_numpy()).all()
                and np.allclose(ours["prob"].to_numpy(float), ref["prob"].to_numpy(float), atol=1e-9))


def run_validation(out_dir: Path) -> pd.DataFrame:
    """Every validation contract through every stage (saved mode). A failure is logged, not raised, so one bad
    contract can't hide the rest. Writes run_log.csv, contract_queue.csv and clause_scores.csv to ``out_dir``,
    plus the full outputs of the top-ranked contract under ``sample/`` as an end-to-end example."""
    import time
    from chunking_util import load_tokenizer
    reference = pd.read_csv(RESULTS_DIR / "evidence_span_extraction" / "regex" / "predictions.csv")
    tokenizer = load_tokenizer()
    log, clauses, flags, results = [], [], [], {}
    for contract_id in validation_ids():
        start = time.time()
        entry = {"contract_id": contract_id, "status": "ok", "error": ""}
        try:
            raw = load_cuad_contract(contract_id)
            result = run_contract(raw, contract_id, "saved")
            tokens = [len(t) for t in tokenizer(result["chunks"]["chunk_text"].tolist())["input_ids"]]
            row = result["contract"].iloc[0]
            entry.update({
                "raw_chars": len(raw), "chunks": len(result["chunks"]), "max_chunk_tokens": max(tokens),
                "categories_found": result["evidence"]["category"].nunique(),
                "fallback_evidence_rows": int((result["evidence"]["method"] == "longest_sentence_fallback").sum()),
                "risk_clauses": int(row["n_risk_clauses"]), "risk_points": row["risk_points"],
                "priority": row["priority"],
                "matches_32_predictions": matches_saved_evidence(
                    result["evidence"], reference[reference["contract_id"] == contract_id]),
            })
            clauses.append(result["clause_scores"])
            flags.append(result["contract"].drop(columns="rank"))
            results[contract_id] = result
        except Exception as exc:   # logged per contract; the summary below fails loudly if anything failed
            entry.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        entry["seconds"] = round(time.time() - start, 1)
        log.append(entry)
        print(f"{len(log):>2}/82 {entry['status']:>6} {contract_id[:70]}")

    out_dir.mkdir(parents=True, exist_ok=True)
    log = pd.DataFrame(log)
    log.to_csv(out_dir / "run_log.csv", index=False)
    if clauses:
        clause_table = pd.concat(clauses, ignore_index=True)
        clause_table.drop(columns="evidence_text").to_csv(out_dir / "clause_scores.csv", index=False)
        contract_table = pd.concat(flags, ignore_index=True)
        order = {p: i for i, p in enumerate(C.PRIORITIES)}
        contract_table = contract_table.assign(_o=contract_table["priority"].map(order)).sort_values(
            ["_o", "risk_points", "n_high", "max_score", "contract_id"],
            ascending=[True, False, False, False, True]).drop(columns="_o")
        contract_table.insert(0, "rank", range(1, len(contract_table) + 1))
        contract_table.to_csv(out_dir / "contract_queue.csv", index=False)
        top = contract_table.iloc[0]
        sample = results[top["contract_id"]]
        sample["report"] = C.render_report(top["contract_id"], top, sample["clause_scores"],
                                           set(sample["evidence"]["category"]),
                                           "saved ModernBERT ensemble_top2 probabilities with regex evidence sentences",
                                           n_contracts=len(contract_table))
        save_outputs(sample, out_dir / "sample" / safe_name(top["contract_id"]))
        if len(contract_table) == 82:
            from scipy.stats import spearmanr
            both = gold_vs_model_contracts(contract_table)
            both.to_csv(out_dir / "gold_vs_model_contracts.csv", index=False)
            rho = spearmanr(both["model_points"], both["gold_points"])[0]
            print(f"gold vs model: risk points Spearman {rho:.3f}, same priority "
                  f"{(both['model_priority'] == both['gold_priority']).sum()} of {len(both)}")
    return log


def gold_vs_model_contracts(contract_queue: pd.DataFrame) -> pd.DataFrame:
    """The same triage run on the CUAD gold spans of the same contracts, next to the model-based result.

    Shows how much classifier and evidence errors move each contract's priority (#38).
    """
    gold_clauses, gold_flags, _ = C.gold_clause_scores(["val_contracts.txt"])
    gold = C.triage(gold_clauses, gold_flags).set_index("contract_id")
    model = contract_queue.set_index("contract_id")
    assert set(gold.index) == set(model.index), "gold and model runs cover different contracts"
    out = pd.DataFrame({"model_rank": model["rank"], "model_points": model["risk_points"],
                        "model_priority": model["priority"]}).join(
        pd.DataFrame({"gold_rank": gold["rank"], "gold_points": gold["risk_points"], "gold_priority": gold["priority"]}))
    return out.reset_index().sort_values("model_rank")


def safe_name(contract_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", contract_id)[:80].strip("_")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--all-val", action="store_true",
                        help="run every validation contract (saved mode) and log failures (issue #38)")
    source.add_argument("--contract-id", help="a validation contract id (saved probabilities, no weights needed)")
    source.add_argument("--text-file", type=Path, help="any plain-text contract (live model)")
    parser.add_argument("--live", action="store_true", help="with --contract-id: run the model instead of saved output")
    parser.add_argument("--model-root", type=Path, default=None, help="folder holding <run>/model/ (live mode)")
    parser.add_argument("--device", default=None, help="cpu or cuda (live mode)")
    parser.add_argument("--out-dir", type=Path, default=None, help="default: results/triage_pipeline/<contract>/")
    args = parser.parse_args()

    if args.all_val:
        out_dir = args.out_dir or OUTPUT_DIR / "validation"
        log = run_validation(out_dir)
        failed = log[log["status"] != "ok"]
        print(f"\n{len(log) - len(failed)} of {len(log)} contracts ran cleanly -> {out_dir}")
        if len(failed):
            raise SystemExit(f"{len(failed)} contracts failed; see run_log.csv:\n" + failed["error"].to_string())
        return
    if args.text_file:
        contract_id, raw = args.text_file.stem, args.text_file.read_text(encoding="utf-8")
        mode = "live"
    else:
        contract_id, raw = args.contract_id, load_cuad_contract(args.contract_id)
        mode = "live" if args.live else "saved"
        if mode == "saved" and contract_id not in validation_ids():
            parser.error("saved probabilities exist only for the 82 validation contracts; add --live to run the model")
    live_kwargs = {"model_root": args.model_root, "device": args.device} if mode == "live" else {}
    result = run_contract(raw, contract_id, mode, **live_kwargs)
    out_dir = args.out_dir or OUTPUT_DIR / safe_name(contract_id)
    save_outputs(result, out_dir)
    row = result["contract"].iloc[0]
    print(f"{contract_id}: {len(result['chunks'])} chunks, {result['evidence']['category'].nunique()} categories found, "
          f"{row['risk_points']:g} risk points -> {row['priority']}")
    print(f"report: {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
