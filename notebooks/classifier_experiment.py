"""Pre-registered no-GPU experiment: TF-IDF blend and cut-off rules (docs/classifier_experiment_plan.md).

Every choice is made by 5-fold cross-validation within the 66 tune contracts; validation is scored once at the
end. Run from the repository root (no GPU; a few minutes):

    python notebooks/classifier_experiment.py                      # tune cross-validation only
    python notebooks/classifier_experiment.py --score-validation   # the one validation run, after that
    python notebooks/classifier_experiment.py --write-cutoffs      # put the adopted cut-offs in the pipeline

``--write-cutoffs`` refits the adopted rule (contract-level best F1, w = 0) on all 66 tune contracts and writes
it to ``results/error_analysis/selected_thresholds.csv`` as ``threshold_ensemble_top2``, the column the
pipeline reads. The earlier chunk-level cut-offs are kept there as ``threshold_ensemble_top2_chunk_f1``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import contract_level_eval as E
import risk_rules as R

REPO_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_DIR / "results" / "classifier_experiment"
WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.5)
RULES = ("chunk_best_f1", "contract_best_f1", "contract_recall_80")
CURRENT = (0.0, "chunk_best_f1")
MIN_POSITIVES = 3            # fewer positive contracts in the fitting data -> shared (median) cut-off
TARGET_RECALL = 0.80
N_FOLDS, N_BOOTSTRAP, SEED = 5, 1000, 0
EPS = 1e-6
RISK = set(E.RISK_CATEGORIES)


# --------------------------------------------------------------------------- scores

def tfidf_probs(categories: list[str]) -> dict[str, pd.DataFrame]:
    """The TF-IDF baseline exactly as in error_analysis.ipynb, for tune and validation chunks (cached)."""
    cache = {s: OUTPUT_DIR / f"tfidf_{s}_probs.parquet" for s in ("tune", "val")}
    if all(p.exists() for p in cache.values()):
        return {s: pd.read_parquet(p) for s, p in cache.items()}
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    chunks = pd.read_parquet(E.PROCESSED / "chunks_df.parquet")
    chunks = chunks[chunks["chunk_start"] >= 0]
    labels = (pd.read_parquet(E.PROCESSED / "chunk_labels_df.parquet")
              .pivot_table(index="chunk_id", columns="category", values="label", aggfunc="max", fill_value=0)
              .reindex(columns=categories, fill_value=0))
    train = chunks[chunks["contract_id"].isin(E.read_ids("train"))]
    y_train = labels.reindex(train["chunk_id"]).fillna(0).to_numpy().astype(int)
    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")
    x_train = vectorizer.fit_transform(train["chunk_text"])
    out = {}
    targets = {s: E.ensemble_probs(s)[["chunk_id", "contract_id"]] for s in ("tune", "val")}
    texts = chunks.set_index("chunk_id")["chunk_text"]
    x = {s: vectorizer.transform(texts.reindex(t["chunk_id"]).fillna("")) for s, t in targets.items()}
    rng = np.random.default_rng(0)
    probs = {s: np.zeros((len(t), len(categories))) for s, t in targets.items()}
    for i in range(len(categories)):
        col = y_train[:, i]
        pos, neg = col == 1, col == 0
        keep = pos | (neg & (rng.random(len(col)) < min(1.0, pos.sum() / max(1, neg.sum()))))
        clf = LogisticRegression(max_iter=1000).fit(x_train[keep], col[keep])
        for s in probs:
            probs[s][:, i] = clf.predict_proba(x[s])[:, 1]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for s, t in targets.items():
        out[s] = pd.concat([t.reset_index(drop=True), pd.DataFrame(probs[s], columns=categories)], axis=1)
        out[s].to_parquet(cache[s], index=False)
    return out


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


class Split:
    """Chunk- and contract-level scores for one split, for any blend weight."""

    def __init__(self, transformer: pd.DataFrame, tfidf: pd.DataFrame, chunk_labels: pd.DataFrame, categories):
        assert transformer["chunk_id"].tolist() == tfidf["chunk_id"].tolist()
        self.categories = list(categories)
        self.chunk_contract = transformer["contract_id"].to_numpy()
        self.zt, self.zb = logit(transformer[self.categories]), logit(tfidf[self.categories])
        lab = (chunk_labels[chunk_labels["chunk_id"].isin(transformer["chunk_id"])]
               .pivot_table(index="chunk_id", columns="category", values="label", aggfunc="max", fill_value=0))
        self.y_chunk = lab.reindex(index=transformer["chunk_id"], columns=self.categories).fillna(0).to_numpy().astype(bool)
        self.contracts = np.array(sorted(set(self.chunk_contract)))
        self.row_of = pd.Series(np.arange(len(self.contracts)), index=self.contracts)
        codes = self.row_of[self.chunk_contract].to_numpy()
        self.codes = codes
        self.y = np.zeros((len(self.contracts), len(self.categories)), bool)
        np.logical_or.at(self.y, codes, self.y_chunk)

    def chunk_scores(self, w: float) -> np.ndarray:
        return (1 - w) * self.zt + w * self.zb

    def contract_scores(self, w: float) -> np.ndarray:
        z = self.chunk_scores(w)
        out = np.full((len(self.contracts), z.shape[1]), -np.inf)
        np.maximum.at(out, self.codes, z)
        return out


# --------------------------------------------------------------------------- metrics

def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    """Same as sklearn's average_precision_score (distinct-score steps), vectorised for the bootstrap."""
    n_pos = y.sum()
    if n_pos == 0:
        return np.nan
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    tp, fp = np.cumsum(y), np.cumsum(~y)
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]          # last index of each distinct score
    precision, recall = tp[last] / (tp[last] + fp[last]), tp[last] / n_pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def macro_ap(y: np.ndarray, s: np.ndarray, cols) -> float:
    return float(np.nanmean([average_precision(y[:, j], s[:, j]) for j in cols]))


def f1_table(y: np.ndarray, flags: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tp, fp, fn = (flags & y).sum(0), (flags & ~y).sum(0), (~flags & y).sum(0)
    return tp, fp, fn


def macro_f1(y, flags, cols) -> float:
    tp, fp, fn = f1_table(y[:, cols], flags[:, cols])
    denom = 2 * tp + fp + fn
    return float(np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)))


def flag_summary(y, flags, categories, cols) -> dict:
    tp, fp, fn = f1_table(y, flags)
    risk_cols = [j for j in cols if categories[j] in RISK]
    return {"macro_f1": macro_f1(y, flags, cols), "risk_macro_f1": macro_f1(y, flags, risk_cols),
            "micro_precision": float(tp.sum() / max(1, tp.sum() + fp.sum())),
            "micro_recall": float(tp.sum() / max(1, tp.sum() + fn.sum())), "flags": int(flags.sum())}


# --------------------------------------------------------------------------- cut-off rules

def best_f1_cutoff(y: np.ndarray, s: np.ndarray) -> float:
    """Cut-off with the highest F1 (ties: the higher cut-off). No positives: never flag."""
    if y.sum() == 0:
        return np.inf
    order = np.argsort(-s, kind="mergesort")
    ys, ss = y[order], s[order]
    tp = np.cumsum(ys)
    f1 = 2 * tp / (np.arange(1, len(ys) + 1) + y.sum())
    last = np.r_[np.flatnonzero(np.diff(ss)), len(ss) - 1]
    best = last[np.argmax(f1[last])]
    return float(ss[best])


def recall_cutoff(y: np.ndarray, s: np.ndarray, target: float = TARGET_RECALL) -> float:
    pos = np.sort(s[y])[::-1]
    if len(pos) == 0:
        return np.inf
    return float(pos[int(np.ceil(target * len(pos))) - 1])


def fit_cutoffs(split: Split, w: float, rule: str, contract_rows: np.ndarray) -> np.ndarray:
    """Per-category cut-offs from the contracts in ``contract_rows`` (fitting data only)."""
    k = len(split.categories)
    if rule == "chunk_best_f1":
        chunk_mask = np.isin(split.codes, contract_rows)
        z, y = split.chunk_scores(w)[chunk_mask], split.y_chunk[chunk_mask]
        return np.array([best_f1_cutoff(y[:, j], z[:, j]) for j in range(k)])
    z, y = split.contract_scores(w)[contract_rows], split.y[contract_rows]
    fn = best_f1_cutoff if rule == "contract_best_f1" else recall_cutoff
    cut = np.array([fn(y[:, j], z[:, j]) for j in range(k)])
    few = y.sum(0) < MIN_POSITIVES
    shared = np.median(cut[~few & np.isfinite(cut)])
    cut[few] = shared
    return cut


# --------------------------------------------------------------------------- cross-validation within tune

def folds(n: int, k: int = N_FOLDS, seed: int = SEED) -> list[np.ndarray]:
    order = np.random.default_rng(seed).permutation(n)
    return [np.sort(order[i::k]) for i in range(k)]


def cv_weight(split: Split, cols) -> tuple[np.ndarray, list[float]]:
    """Held-out contract scores when w is chosen by macro AP on the other folds; and the w chosen per fold."""
    held = np.zeros((len(split.contracts), len(split.categories)))
    chosen = []
    scores = {w: split.contract_scores(w) for w in WEIGHTS}
    for test in folds(len(split.contracts)):
        fit = np.setdiff1d(np.arange(len(split.contracts)), test)
        w = max(WEIGHTS, key=lambda w: (macro_ap(split.y[fit], scores[w][fit], cols), -w))
        chosen.append(w)
        held[test] = scores[w][test]
    return held, chosen


def cv_flags(split: Split, w: float, rule: str) -> np.ndarray:
    z = split.contract_scores(w)
    flags = np.zeros_like(split.y)
    for test in folds(len(split.contracts)):
        fit = np.setdiff1d(np.arange(len(split.contracts)), test)
        flags[test] = z[test] >= fit_cutoffs(split, w, rule, fit)
    return flags


def paired_bootstrap(metric, a, b, n: int, reps: int = N_BOOTSTRAP, seed: int = SEED) -> dict:
    """metric(a, idx) - metric(b, idx), resampling contracts."""
    rng = np.random.default_rng(seed)
    point = metric(a, np.arange(n)) - metric(b, np.arange(n))
    draws = [metric(a, i) - metric(b, i) for i in (rng.integers(0, n, n) for _ in range(reps))]
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return {"difference": float(point), "ci95": [float(lo), float(hi)], "above_zero": bool(lo > 0)}


# --------------------------------------------------------------------------- run

def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--score-validation", action="store_true", help="the single validation run (plan)")
    parser.add_argument("--write-cutoffs", action="store_true", help="write the adopted cut-offs for the pipeline")
    args = parser.parse_args()
    if args.write_cutoffs:
        write_cutoffs()
        return
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    chunk_labels = pd.read_parquet(E.PROCESSED / "chunk_labels_df.parquet")
    transformer = {s: E.ensemble_probs(s) for s in ("tune", "val")}
    categories = [c for c in transformer["tune"].columns if c not in ("chunk_id", "contract_id")]
    tfidf = tfidf_probs(categories)
    tune = Split(transformer["tune"], tfidf["tune"], chunk_labels, categories)
    val = Split(transformer["val"], tfidf["val"], chunk_labels, categories)
    cols = [j for j in range(len(categories)) if tune.y[:, j].any()]
    report = {"plan": "docs/classifier_experiment_plan.md", "tune_contracts": len(tune.contracts),
              "categories_scored": len(cols)}

    # Step 1: blend weight, by held-out macro AP
    held, chosen = cv_weight(tune, cols)
    base = tune.contract_scores(0.0)
    ap = lambda s, i: macro_ap(tune.y[i], s[i], cols)
    step1 = paired_bootstrap(ap, held, base, len(tune.contracts))
    w_all = max(WEIGHTS, key=lambda w: (macro_ap(tune.y, tune.contract_scores(w), cols), -w))
    report["step1_weight"] = {"weights_chosen_per_fold": chosen, "weight_on_all_tune": w_all,
                              "heldout_macro_ap_procedure": ap(held, np.arange(len(held))),
                              "heldout_macro_ap_w0": ap(base, np.arange(len(base))),
                              "procedure_minus_w0": step1}
    w = w_all if step1["above_zero"] else 0.0
    report["step1_weight"]["adopted"] = w

    # Step 2: cut-off rule at that w, by held-out macro F1
    flags = {rule: cv_flags(tune, w, rule) for rule in RULES}
    f1 = lambda f, i: macro_f1(tune.y[i], f[i], cols)
    rows = {rule: {**flag_summary(tune.y, f, categories, cols),          # each rule vs the current rule, same w
                   "vs_chunk_best_f1": paired_bootstrap(f1, f, flags["chunk_best_f1"], len(tune.contracts))}
            for rule, f in flags.items()}
    best_rule = max(RULES, key=lambda r: (rows[r]["macro_f1"], r == "chunk_best_f1"))
    adopt_rule = best_rule if rows[best_rule]["vs_chunk_best_f1"]["above_zero"] else "chunk_best_f1"
    report["step2_cutoff_rule"] = {"heldout_by_rule": rows, "best_by_macro_f1": best_rule, "adopted": adopt_rule}
    report["adopted"] = {"weight": w, "rule": adopt_rule, "is_current_setup": (w, adopt_rule) == CURRENT}

    if not args.score_validation:
        (OUTPUT_DIR / "summary_tune.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return
    assert not (OUTPUT_DIR / "summary.json").exists(), "validation was already scored once (plan)"

    # Once: refit on all tune, score validation
    all_tune = np.arange(len(tune.contracts))
    vcols = [j for j in range(len(categories)) if val.y[:, j].any()]
    result = {}
    setups = {"current": CURRENT, "adopted": (w, adopt_rule)}
    vflags = {}
    for name, (ww, rule) in setups.items():
        cut = fit_cutoffs(tune, ww, rule, all_tune)
        vflags[name] = val.contract_scores(ww) >= cut
        result[name] = {"weight": ww, "rule": rule,
                        "macro_ap": macro_ap(val.y, val.contract_scores(ww), vcols),
                        **flag_summary(val.y, vflags[name], categories, vcols)}
    if setups["adopted"] != CURRENT:
        vf1 = lambda f, i: macro_f1(val.y[i], f[i], vcols)
        result["adopted_minus_current_macro_f1"] = paired_bootstrap(vf1, vflags["adopted"], vflags["current"],
                                                                    len(val.contracts))
    report["validation_once"] = result

    write_per_category(tune, flags, categories)
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def write_cutoffs() -> None:
    """Refit the adopted rule on all of tune and store it where the pipeline reads its cut-offs."""
    summary = json.loads((OUTPUT_DIR / "summary.json").read_text(encoding="utf-8"))["adopted"]
    w, rule = summary["weight"], summary["rule"]
    chunk_labels = pd.read_parquet(E.PROCESSED / "chunk_labels_df.parquet")
    probs = E.ensemble_probs("tune")
    categories = [c for c in probs.columns if c not in ("chunk_id", "contract_id")]
    tune = Split(probs, tfidf_probs(categories)["tune"], chunk_labels, categories)
    z = fit_cutoffs(tune, w, rule, np.arange(len(tune.contracts)))
    p = 1 / (1 + np.exp(-z))
    p = np.floor(p * 1e6) / 1e6          # round down, so the contract that set a cut-off still reaches it
    table = pd.read_csv(E.THRESHOLDS)
    if "threshold_ensemble_top2_chunk_f1" not in table:
        table.insert(2, "threshold_ensemble_top2_chunk_f1", table["threshold_ensemble_top2"])
    table["threshold_ensemble_top2"] = table["category"].map(dict(zip(categories, p)))
    assert table["threshold_ensemble_top2"].between(0, 1).all()
    table.to_csv(E.THRESHOLDS, index=False)
    print(f"wrote {rule} cut-offs (w = {w}) for {len(table)} categories to {E.THRESHOLDS}")


def write_per_category(tune: Split, flags: dict, categories) -> None:
    per_cat = pd.DataFrame({"category": categories, "tune_positive_contracts": tune.y.sum(0),
                            **{f"tune_cv_f1_{r}": [np.nan] * len(categories) for r in RULES}})
    for r, f in flags.items():
        tp, fp, fn = f1_table(tune.y, f)
        per_cat[f"tune_cv_f1_{r}"] = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), np.nan)
    per_cat.to_csv(OUTPUT_DIR / "per_category_tune_cv.csv", index=False)


if __name__ == "__main__":
    main()
