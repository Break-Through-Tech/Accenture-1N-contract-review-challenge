"""The single, pre-registered evaluation on the CUAD test set (docs/test_evaluation_plan.md).

Two stages, each run **once**:

1. ``predict`` (needs the fine-tuned weights, e.g. on Colab): runs the frozen pipeline live on every test.json
   contract, exactly as a user would get it, and saves the probabilities, evidence, clause scores and queue.
   Reads only the contract **text** from test.json.
2. ``evaluate`` (no GPU): reads the CUAD labels in test.json for the first time and computes the plan's metrics.

    python notebooks/test_run.py predict --model-root /content/drive/MyDrive/cuad_finetune/runs
    python notebooks/test_run.py evaluate

Both refuse to run on uncommitted code, record the commit hash, and refuse to overwrite earlier results.
Nothing here is tuned: cut-offs, weights and rules are read from the committed files.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

import contract_level_eval as E
import contract_scoring as C
import risk_rules as R

REPO_DIR = Path(__file__).resolve().parent.parent
TEST_JSON = REPO_DIR / "data" / "cuad" / "test.json"
OUTPUT_DIR = REPO_DIR / "results" / "test_run"
N_TEST = 102
BETA = 2.0
N_BOOTSTRAP, SEED = 1000, 0
RISK_13 = sorted(R.RULES)                                   # primary: the 13 risk-scored categories
RISK_14 = RISK_13 + [R.CAP]                                 # secondary: plus Cap On Liability (original plan)


# --------------------------------------------------------------------------- guards

def commit_hash() -> str:
    """HEAD of the repository; refuses if tracked code or settings have uncommitted changes."""
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_DIR,
                           capture_output=True, text=True, check=True).stdout.strip()
    assert not dirty, f"commit everything before the test run; uncommitted changes:\n{dirty}"
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_DIR, capture_output=True, text=True,
                          check=True).stdout.strip()


def test_contracts() -> dict[str, str]:
    """title -> raw contract text from test.json (text only; no labels are read here)."""
    docs = json.loads(TEST_JSON.read_text(encoding="utf-8"))["data"]
    out = {}
    for doc in docs:
        assert len(doc["paragraphs"]) == 1, f"{doc['title']}: expected one paragraph"
        out[doc["title"]] = doc["paragraphs"][0]["context"]
    assert len(out) == N_TEST, f"expected {N_TEST} test contracts, found {len(out)}"
    return out


# --------------------------------------------------------------------------- stage 1: predict

def predict(model_root: str | None) -> None:
    import triage_pipeline as P

    done = OUTPUT_DIR / "predict_meta.json"
    assert not done.exists(), "the test predictions were already made once (plan)"
    meta = {"commit": commit_hash(), "started_utc": datetime.now(timezone.utc).isoformat(), "mode": "live"}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log, preds, clauses, queue, evidence = [], [], [], [], []
    for i, (contract_id, raw) in enumerate(test_contracts().items(), 1):
        start, entry = time.time(), {"contract_id": contract_id, "status": "ok", "error": ""}
        try:
            result = P.run_contract(raw, contract_id, "live", model_root=model_root)
            preds.append(result["pred"][["contract_id", "chunk_id", "chunk_start", "chunk_end", "category", "prob"]])
            clauses.append(result["clause_scores"])
            queue.append(result["contract"].drop(columns="rank"))
            evidence.append(result["evidence"].assign(chunk_ids=result["evidence"]["chunk_ids"].map(";".join)))
        except Exception as exc:          # logged, and the stage fails loudly at the end
            entry.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        entry["seconds"] = round(time.time() - start, 1)
        log.append(entry)
        print(f"{i:>3}/{N_TEST} {entry['status']:>6} {contract_id[:70]}")
    pd.DataFrame(log).to_csv(OUTPUT_DIR / "predict_log.csv", index=False)
    failed = [e["contract_id"] for e in log if e["status"] != "ok"]
    assert not failed, f"{len(failed)} contracts failed; see predict_log.csv (nothing else written)"
    pd.concat(preds).to_parquet(OUTPUT_DIR / "test_probs.parquet", index=False)
    pd.concat(clauses).to_csv(OUTPUT_DIR / "clause_scores.csv", index=False)
    pd.concat(evidence).to_csv(OUTPUT_DIR / "evidence.csv", index=False)
    pd.concat(queue).to_csv(OUTPUT_DIR / "contract_queue.csv", index=False)   # one row per contract, as reported
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
    done.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"saved to {OUTPUT_DIR}; next: python notebooks/test_run.py evaluate")


# --------------------------------------------------------------------------- stage 2: evaluate

def fbeta(tp, fp, fn, beta: float = BETA) -> np.ndarray:
    b2 = beta ** 2
    denom = (1 + b2) * tp + b2 * fn + fp
    return np.where(denom > 0, (1 + b2) * tp / np.maximum(denom, 1), 0.0)


def flag_metrics(y: pd.DataFrame, flags: pd.DataFrame, categories) -> pd.DataFrame:
    """Per category: positives, flags, precision, recall, F1, F2 (contract level)."""
    yy, ff = y[categories].to_numpy(bool), flags[categories].to_numpy(bool)
    tp, fp, fn = (ff & yy).sum(0), (ff & ~yy).sum(0), (~ff & yy).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return pd.DataFrame({"category": categories, "positive_contracts": yy.sum(0), "flags": ff.sum(0),
                             "precision": tp / (tp + fp), "recall": tp / (tp + fn),
                             "f1": fbeta(tp, fp, fn, 1.0), "f2": fbeta(tp, fp, fn)})


def macro_f2(y, flags, categories, idx=None) -> float:
    if idx is not None:
        y, flags = y.iloc[idx], flags.iloc[idx]
    table = flag_metrics(y, flags, categories)
    return float(table.loc[table["positive_contracts"] > 0, "f2"].mean())


def interval(fn, n: int, reps: int = N_BOOTSTRAP, seed: int = SEED) -> list[float]:
    rng = np.random.default_rng(seed)
    draws = [fn(rng.integers(0, n, n)) for _ in range(reps)]
    return [float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5))]


def warning_metrics(raised: pd.Series, truth: pd.Series) -> dict:
    tp, fp, fn = int((raised & truth).sum()), int((raised & ~truth).sum()), int((~raised & truth).sum())
    return {"warnings": int(raised.sum()), "contracts_where_true": int(truth.sum()),
            "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None}


def evaluate() -> None:
    from risk_validation_set import load_gold_spans

    out_path = OUTPUT_DIR / "summary.json"
    assert not out_path.exists(), "the test set was already evaluated once (plan)"
    assert (OUTPUT_DIR / "predict_meta.json").exists(), "run the predict stage first"
    predict_meta = json.loads((OUTPUT_DIR / "predict_meta.json").read_text(encoding="utf-8"))
    commit = commit_hash()
    probs = pd.read_parquet(OUTPUT_DIR / "test_probs.parquet")
    queue = pd.read_csv(OUTPUT_DIR / "contract_queue.csv", keep_default_na=False).set_index("contract_id")
    cutoffs = pd.read_csv(E.THRESHOLDS).set_index("category")["threshold_ensemble_top2"]
    ids = sorted(probs["contract_id"].unique())
    assert len(ids) == N_TEST and set(ids) == set(queue.index)

    gold = load_gold_spans(TEST_JSON, ids)                     # the first time test labels are read
    categories = sorted(probs["category"].unique())
    best = probs.pivot_table(index="contract_id", columns="category", values="prob", aggfunc="max").reindex(ids)
    flags = best.ge(cutoffs.reindex(categories), axis=1)
    y = (gold.assign(v=True).pivot_table(index="contract_id", columns="category", values="v", aggfunc="any")
         .reindex(index=ids, columns=categories).fillna(False).astype(bool))

    risk = flag_metrics(y, flags, RISK_14)
    n = len(ids)
    summary = {"plan": "docs/test_evaluation_plan.md", "commit_evaluate": commit,
               "commit_predict": predict_meta["commit"], "contracts": n,
               "primary_macro_f2_13_risk": {"value": macro_f2(y, flags, RISK_13),
                                            "ci95": interval(lambda i: macro_f2(y, flags, RISK_13, i), n)},
               "secondary_macro_f2_14": {"value": macro_f2(y, flags, RISK_14),
                                         "ci95": interval(lambda i: macro_f2(y, flags, RISK_14, i), n)},
               "flags_per_contract_14": float(flags[RISK_14].sum().sum() / n)}

    has = [c for c in categories if y[c].any()]
    yy, ss = y[has].to_numpy(), best[has].to_numpy()
    all_flags = flag_metrics(y, flags, has)
    summary["all_categories"] = {
        "categories_with_positives": len(has),
        "contract_macro_ap": float(np.mean([average_precision_score(yy[:, j], ss[:, j]) for j in range(len(has))])),
        "contract_macro_f1": float(all_flags["f1"].mean())}
    chunk_y = _chunk_labels(probs, gold)
    chunk_ap = [average_precision_score(chunk_y[c], probs.loc[probs["category"] == c, "prob"])
                for c in categories if chunk_y[c].any()]
    summary["all_categories"]["chunk_macro_ap"] = float(np.mean(chunk_ap))

    no_cap = queue["not_found_flags"].str.contains(R.FLAG_NO_CAP, regex=False)
    summary["warning_no_cap"] = warning_metrics(no_cap.reindex(ids), ~y[R.CAP])
    gold_clauses, gold_flags = R.score_contracts(
        gold.sort_values(["contract_id", "category", "annotation_start"])[["contract_id", "category", "evidence_text"]],
        ids)
    summary["warning_renewal_no_notice_gold_only"] = int(
        gold_flags["not_found_flags"].fillna("").str.contains(R.FLAG_RENEWAL_NO_NOTICE, regex=False).sum())

    gold_queue = C.triage(gold_clauses, gold_flags).set_index("contract_id").reindex(ids)
    model_queue = queue.reindex(ids)
    gold_rf, model_rf = gold_queue["priority"] == "Review first", model_queue["priority"] == "Review first"
    summary["queue"] = {
        "spearman_risk_points": float(spearmanr(model_queue["risk_points"].astype(float),
                                                gold_queue["risk_points"].astype(float))[0]),
        "same_priority": int((model_queue["priority"] == gold_queue["priority"]).sum()),
        "model_priorities": model_queue["priority"].value_counts().to_dict(),
        "gold_review_first": int(gold_rf.sum()), "gold_review_first_found": int((gold_rf & model_rf).sum()),
        "review_first_extra": int((model_rf & ~gold_rf).sum())}

    risk.to_csv(OUTPUT_DIR / "per_category_risk.csv", index=False)
    all_flags.to_csv(OUTPUT_DIR / "per_category_all.csv", index=False)
    pd.DataFrame({"model": model_queue["priority"], "gold": gold_queue["priority"],
                  "model_points": model_queue["risk_points"], "gold_points": gold_queue["risk_points"]}
                 ).to_csv(OUTPUT_DIR / "queue_vs_gold.csv")
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def _chunk_labels(probs: pd.DataFrame, gold: pd.DataFrame) -> dict[str, pd.Series]:
    """Per category, a chunk label (gold span overlaps the chunk) aligned with that category's probability rows."""
    spans = gold.assign(end=gold["annotation_start"] + gold["evidence_text"].str.len())
    out = {}
    for c, rows in probs.groupby("category", sort=False):
        s = spans[spans["category"] == c]
        m = rows[["contract_id", "chunk_start", "chunk_end"]].reset_index().merge(
            s[["contract_id", "annotation_start", "end"]], on="contract_id")
        hit = m[(m["chunk_start"] < m["end"]) & (m["chunk_end"] > m["annotation_start"])]["index"]
        out[c] = rows.index.isin(set(hit))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--model-root", default=None, help="folder with the fine-tuned runs (or set CUAD_MODEL_ROOT)")
    sub.add_parser("evaluate")
    args = parser.parse_args()
    predict(args.model_root) if args.stage == "predict" else evaluate()


if __name__ == "__main__":
    main()
