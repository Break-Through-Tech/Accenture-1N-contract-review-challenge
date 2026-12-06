"""Round 2 of the pre-registered cut-off experiment (docs/classifier_experiment_plan.md, "Round 2").

F2 cut-offs for the 14 risk categories vs the current contract-level F1 cut-offs, judged on tune by held-out
contract-level macro F2 over those categories (the test set's primary metric). Run from the repository root:

    python notebooks/cutoff_round2.py                      # tune cross-validation and the decision
    python notebooks/cutoff_round2.py --score-validation   # the one validation run, after that
    python notebooks/cutoff_round2.py --write-cutoffs      # only if adopted: put the cut-offs in the pipeline
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import classifier_experiment as X
import contract_level_eval as E

OUTPUT_DIR = X.OUTPUT_DIR / "round2"
BETA = 2.0
# Deviation from the plan (recorded in docs/test_evaluation_plan.md, "Deviations"): Cap On Liability raises a
# warning when it is *absent*, so recall-weighting its presence is backwards. It keeps its round-1 cut-off.
KEEP_ROUND1 = ("Cap On Liability",)


def best_fbeta_cutoff(y: np.ndarray, s: np.ndarray, beta: float = BETA) -> float:
    """Cut-off with the highest F-beta (ties: the higher cut-off). No positives: never flag."""
    if y.sum() == 0:
        return np.inf
    order = np.argsort(-s, kind="mergesort")
    ys, ss = y[order], s[order]
    tp = np.cumsum(ys)
    fbeta = (1 + beta ** 2) * tp / (np.arange(1, len(ys) + 1) + beta ** 2 * y.sum())
    last = np.r_[np.flatnonzero(np.diff(ss)), len(ss) - 1]
    return float(ss[last[np.argmax(fbeta[last])]])


def macro_fbeta(y: np.ndarray, flags: np.ndarray, cols, beta: float = BETA) -> float:
    tp, fp, fn = X.f1_table(y[:, cols], flags[:, cols])
    b2 = beta ** 2
    denom = (1 + b2) * tp + b2 * fn + fp
    return float(np.mean(np.where(denom > 0, (1 + b2) * tp / np.maximum(denom, 1), 0.0)))


def fit(split: X.Split, rule: str, rows: np.ndarray, risk_cols) -> np.ndarray:
    """``current`` = contract_best_f1 everywhere; ``f2_risk`` = F2 cut-offs on the risk categories, F1 elsewhere."""
    current = X.fit_cutoffs(split, 0.0, "contract_best_f1", rows)
    if rule == "current":
        return current
    z, y = split.contract_scores(0.0)[rows], split.y[rows]
    f2 = np.array([best_fbeta_cutoff(y[:, j], z[:, j]) for j in range(z.shape[1])])
    few = y.sum(0) < X.MIN_POSITIVES
    f2[few] = np.median(f2[~few & np.isfinite(f2)])          # the same fallback, under the same rule
    out = current.copy()
    out[risk_cols] = f2[risk_cols]
    return out


def cv_flags(split: X.Split, rule: str, risk_cols) -> np.ndarray:
    z = split.contract_scores(0.0)
    flags = np.zeros_like(split.y)
    for test in X.folds(len(split.contracts)):
        rows = np.setdiff1d(np.arange(len(split.contracts)), test)
        flags[test] = z[test] >= fit(split, rule, rows, risk_cols)
    return flags


def describe(y, flags, cols, risk_cols) -> dict:
    tp, fp, fn = X.f1_table(y[:, risk_cols], flags[:, risk_cols])
    with np.errstate(invalid="ignore", divide="ignore"):
        recall, precision = tp / (tp + fn), tp / (tp + fp)
    return {"risk_macro_f2": macro_fbeta(y, flags, risk_cols),
            "risk_macro_recall": float(np.nanmean(recall)), "risk_macro_precision": float(np.nanmean(precision)),
            "risk_flags_per_contract": float(flags[:, risk_cols].sum() / len(y)),
            "all_macro_f1": X.macro_f1(y, flags, cols)}


def load():
    chunk_labels = pd.read_parquet(E.PROCESSED / "chunk_labels_df.parquet")
    transformer = {s: E.ensemble_probs(s) for s in ("tune", "val")}
    categories = [c for c in transformer["tune"].columns if c not in ("chunk_id", "contract_id")]
    tfidf = X.tfidf_probs(categories)          # cached; only needed to build the Split objects
    splits = {s: X.Split(transformer[s], tfidf[s], chunk_labels, categories) for s in ("tune", "val")}
    risk = [categories.index(c) for c in E.RISK_CATEGORIES]
    return splits, categories, risk


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--score-validation", action="store_true")
    parser.add_argument("--write-cutoffs", action="store_true")
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (splits, categories, risk) = load()
    tune, val = splits["tune"], splits["val"]

    if args.write_cutoffs:
        decision = json.loads((OUTPUT_DIR / "summary_tune.json").read_text(encoding="utf-8"))["adopted"]
        assert decision == "f2_risk", "round 2 adopted nothing; the round-1 cut-offs stay"
        z = fit(tune, "f2_risk", np.arange(len(tune.contracts)), risk)
        p = np.floor(1 / (1 + np.exp(-z)) * 1e6) / 1e6
        table = pd.read_csv(E.THRESHOLDS)
        if "threshold_ensemble_top2_round1" not in table:
            table.insert(2, "threshold_ensemble_top2_round1", table["threshold_ensemble_top2"])
        table["threshold_ensemble_top2"] = table["category"].map(dict(zip(categories, p)))
        keep = table["category"].isin(KEEP_ROUND1)
        table.loc[keep, "threshold_ensemble_top2"] = table.loc[keep, "threshold_ensemble_top2_round1"]
        table.to_csv(E.THRESHOLDS, index=False)
        print(f"wrote round-2 cut-offs to {E.THRESHOLDS}")
        return

    cols = [j for j in range(len(categories)) if tune.y[:, j].any()]
    flags = {rule: cv_flags(tune, rule, risk) for rule in ("current", "f2_risk")}
    metric = lambda f, i: macro_fbeta(tune.y[i], f[i], risk)
    diff = X.paired_bootstrap(metric, flags["f2_risk"], flags["current"], len(tune.contracts))
    report = {"plan": "docs/classifier_experiment_plan.md (Round 2)",
              "heldout": {rule: describe(tune.y, f, cols, risk) for rule, f in flags.items()},
              "f2_risk_minus_current_risk_macro_f2": diff,
              "adopted": "f2_risk" if diff["above_zero"] else "current"}

    if not args.score_validation:
        (OUTPUT_DIR / "summary_tune.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return
    assert not (OUTPUT_DIR / "summary.json").exists(), "validation was already scored once (plan)"
    vcols = [j for j in range(len(categories)) if val.y[:, j].any()]
    vflags = {rule: val.contract_scores(0.0) >= fit(tune, rule, np.arange(len(tune.contracts)), risk)
              for rule in ("current", "f2_risk")}
    vmetric = lambda f, i: macro_fbeta(val.y[i], f[i], risk)
    report["validation_once"] = {**{rule: describe(val.y, f, vcols, risk) for rule, f in vflags.items()},
                                 "f2_risk_minus_current_risk_macro_f2":
                                     X.paired_bootstrap(vmetric, vflags["f2_risk"], vflags["current"], len(val.contracts))}
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["validation_once"], indent=2))


if __name__ == "__main__":
    main()
