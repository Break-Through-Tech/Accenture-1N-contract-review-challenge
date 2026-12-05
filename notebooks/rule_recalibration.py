"""Blind re-scoring by several AI models and the pre-registered recalibration of the risk rules
(docs/rule_recalibration_plan.md). The annotators are AI models, not people.

Run from the repository root:

    python notebooks/rule_recalibration.py sample      # write the clause sheets (once)
    python notebooks/rule_recalibration.py prompt      # write the prompts to paste into each model
    python notebooks/rule_recalibration.py agreement   # models vs each other only (no rule scores)
    python notebooks/rule_recalibration.py apply       # section 4 of the plan, on tune only
    python notebooks/rule_recalibration.py evaluate    # section 5: v1 vs v2 on validation, run once

``sample`` writes two sets to ``data/annotations_v2/``:

- ``tune/``: the 72 tune clauses (+8 repeats for self-consistency) that an outside AI already scored
  (``results/rule_validation/llm_reference/``), so people and AI can be compared on the same text.
- ``overlap/``: 26 of the 76 #36 validation clauses (2 per category), re-scored blind. Used once, in the final
  evaluation (plan section 5), to check the old #36 files against blind people.

Each model's answer is saved, exactly as returned, as ``data/annotations_v2/<set>/ai_<name>.csv``, and
listed in ``data/annotations_v2/models.csv`` (name, model, version, run_date). ``agreement`` never reads rule
scores. ``apply`` proposes rules v2 (new weights; keep or drop the text
signals) and writes them to ``results/rule_recalibration/proposed_rules_v2.json``. It does **not** change
``risk_rules.py``: freezing rules v2 is a team decision, after the plan's section 4 is signed off.
``test.json`` is never read.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import risk_rules as R
import risk_validation_set as V
import rule_validation as RV

REPO_DIR = Path(__file__).resolve().parent.parent
ANNOTATION_DIR = REPO_DIR / "data" / "annotations_v2"
OUTPUT_DIR = REPO_DIR / "results" / "rule_recalibration"
SETS = ("tune", "overlap")

SEED = 0
TUNE_PER_CATEGORY = 6          # half where a rule signal fired, half where none did
MAX_PER_CONTRACT = 2
N_REPEAT = 8
MAX_CHARS = 1500               # longer clauses are cut at a word boundary and end with " [...]"
OVERLAP_PER_CATEGORY = 2

PRIOR_STRENGTH = 4             # plan section 4: k, fixed before any tune score is seen
FAVOURS = ("one-sided", "mutual", "neutral", "unclear")
AI_GLOB = "ai_*.csv"
MIN_MODELS = 3
MODELS_FILE = "models.csv"
MODEL_COLUMNS = ["name", "model", "version", "run_date"]
PROMPT_HEADER = "prompt_header.md"
WORKED_EXAMPLES = "worked_examples.csv"
MAX_PROMPT_CHARS = 45_000        # some chat tools refuse pastes over 50,000 characters
SHEET_COLUMNS = ["clause_id", "category", "clause_text"]
KEY_COLUMNS = ["clause_id", "contract_id", "category", "rule_score_v1", "signal_fired", "repeat_of"]


# --------------------------------------------------------------------------- sample

def _shown_text(text: str) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= MAX_CHARS else text[:MAX_CHARS].rsplit(" ", 1)[0] + " [...]"


def _signal_fired(reasons) -> bool:
    return any(r.startswith(("+1:", "-1:")) for r in reasons)


def draw_tune(clauses: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """The tune sheet: per category, up to 3 clauses where a signal fired and 3 where none did (topped up from
    either group if one is short), at most 2 per contract; then 8 repeats; then shuffled.

    Same draw as the outside-AI sample (``results/rule_validation/llm_reference/clauses.csv``; tested).
    Columns: clause_id, contract_id, category, evidence_text, clause_text, rule_score_v1, signal_fired, repeat_of.
    """
    rng = random.Random(seed)
    clauses = clauses.copy()
    scored = [R.score_clause(c, t) for c, t in zip(clauses["category"], clauses["evidence_text"])]
    clauses["rule_score_v1"] = [s for s, _ in scored]
    clauses["signal_fired"] = [_signal_fired(rs) for _, rs in scored]

    per_contract: dict[str, int] = {}
    picked = []

    def take(row, chosen):
        chosen.append(row)
        per_contract[row["contract_id"]] = per_contract.get(row["contract_id"], 0) + 1

    def room(row):
        return per_contract.get(row["contract_id"], 0) < MAX_PER_CONTRACT

    for category in sorted(clauses["category"].unique()):
        rows = clauses[clauses["category"] == category].to_dict("records")
        rng.shuffle(rows)
        fired = [r for r in rows if r["signal_fired"]]
        plain = [r for r in rows if not r["signal_fired"]]
        chosen: list[dict] = []
        for group, want in ((fired, TUNE_PER_CATEGORY // 2), (plain, TUNE_PER_CATEGORY - TUNE_PER_CATEGORY // 2)):
            for r in group:
                if r not in chosen and room(r) and sum(c in group for c in chosen) < want:
                    take(r, chosen)
        for r in fired + plain:                          # top up from either group if one is short
            if len(chosen) >= TUNE_PER_CATEGORY:
                break
            if r not in chosen and room(r):
                take(r, chosen)
        picked += chosen

    sample = pd.DataFrame(picked)
    repeats = sample.sample(N_REPEAT, random_state=seed).assign(repeat_of=1)
    sample["repeat_of"] = None
    rows = pd.concat([sample, repeats], ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    rows.insert(0, "clause_id", [f"T{i:03d}" for i in range(1, len(rows) + 1)])
    first = {(r.contract_id, r.category): r.clause_id for r in rows[rows["repeat_of"].isna()].itertuples()}
    rows["repeat_of"] = [None if pd.isna(x) else first[(c, k)]
                         for x, c, k in zip(rows["repeat_of"], rows["contract_id"], rows["category"])]
    rows["clause_text"] = rows["evidence_text"].map(_shown_text)
    return rows[KEY_COLUMNS[:2] + ["category", "evidence_text", "clause_text"] + KEY_COLUMNS[3:]]


def draw_overlap(old_sample: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """2 of #36's validation clauses per category, shuffled and renumbered O01.. so they can't be looked up."""
    rng = random.Random(seed)
    picked = []
    for category in sorted(old_sample["category"].unique()):
        rows = old_sample[old_sample["category"] == category].to_dict("records")
        picked += rng.sample(rows, min(OVERLAP_PER_CATEGORY, len(rows)))
    rng.shuffle(picked)
    out = pd.DataFrame(picked).rename(columns={"clause_id": "old_clause_id"})
    out.insert(0, "clause_id", [f"O{i:02d}" for i in range(1, len(out) + 1)])
    out["clause_text"] = out["evidence_text"].map(_shown_text)
    out["rule_score_v1"] = [R.score_clause(c, t)[0] for c, t in zip(out["category"], out["evidence_text"])]
    return out


def write_set(sheet: pd.DataFrame, key: pd.DataFrame, name: str, annotation_dir: Path, output_dir: Path) -> None:
    """Clause sheet in data/ (no rule output), private key (contracts, rule scores) in results/."""
    folder = annotation_dir / name
    folder.mkdir(parents=True, exist_ok=True)
    started = sorted(p.name for p in folder.glob(AI_GLOB))
    assert not started, f"{name}: scores already exist ({', '.join(started)}); redrawing would invalidate them"
    sheet[SHEET_COLUMNS].to_csv(folder / V.TEMPLATE_FILE, index=False, encoding=V.ENCODING)
    output_dir.mkdir(parents=True, exist_ok=True)
    key.to_csv(output_dir / f"{name}_key.csv", index=False)


def cmd_sample(_args) -> None:
    from risk_validation_set import CUAD_JSON, build_clauses, load_gold_spans, read_ids

    ids = read_ids(R.SPLITS_DIR / "tune_contracts.txt")
    tune = draw_tune(build_clauses(load_gold_spans(CUAD_JSON, ids)))
    write_set(tune, tune[KEY_COLUMNS], "tune", ANNOTATION_DIR, OUTPUT_DIR)
    overlap = draw_overlap(V.read_sample(V.ANNOTATION_DIR))
    write_set(overlap, overlap[["clause_id", "old_clause_id", "contract_id", "category", "rule_score_v1"]],
              "overlap", ANNOTATION_DIR, OUTPUT_DIR)
    print(f"tune: {len(tune)} rows ({tune['repeat_of'].isna().sum()} clauses + {tune['repeat_of'].notna().sum()} "
          f"repeats, {tune['contract_id'].nunique()} contracts); overlap: {len(overlap)} clauses")


# --------------------------------------------------------------------------- prompts

def render_examples(examples: pd.DataFrame) -> str:
    lines = ["## Worked examples", "",
             "These **other** clauses show how the scale is meant to be read. They are not in your list.", ""]
    for score in range(R.MIN_SCORE, R.MAX_SCORE + 1):
        for r in examples[examples["score"].astype(int) == score].itertuples():
            lines += [f"- **Score {score}**, {r.category} ({r.favours}): \"{r.clause_text}\"",
                      f"  *Why:* {r.reason}", ""]
    return "\n".join(lines)


def build_prompts(sheet: pd.DataFrame, header: str, examples: str, max_chars: int = MAX_PROMPT_CHARS) -> list[str]:
    """Split the sheet into as few self-contained prompts as fit in ``max_chars`` each, in sheet order."""
    rows = sheet[SHEET_COLUMNS].rename(columns={"clause_id": "id"})
    lines = [rows.iloc[[i]].to_csv(index=False, header=False) for i in range(len(rows))]
    head = rows.iloc[:0].to_csv(index=False)
    intro = f"{header.rstrip()}\n\n{examples.rstrip()}\n\n## Clauses (CSV: id, category, clause_text)\n\n"
    budget = max_chars - len(intro) - len(head)
    assert budget > max(map(len, lines)), "prompt header and examples leave no room for clauses"
    n_parts = 1
    while True:                                   # equal-sized parts, so each paste is about the same length
        size = math.ceil(len(lines) / n_parts)
        chunks = [lines[i:i + size] for i in range(0, len(lines), size)]
        if all(sum(map(len, c)) <= budget for c in chunks):
            break
        n_parts += 1
    total = len(chunks)
    return [intro.replace("## Clauses", f"## Clauses, part {i} of {total}" if total > 1 else "## Clauses")
            + head + "".join(c) for i, c in enumerate(chunks, 1)]


def cmd_prompt(_args) -> None:
    header = (ANNOTATION_DIR / PROMPT_HEADER).read_text(encoding="utf-8")
    examples = render_examples(pd.read_csv(ANNOTATION_DIR / WORKED_EXAMPLES, encoding=V.ENCODING,
                                           keep_default_na=False))
    for name in SETS:
        folder = ANNOTATION_DIR / name
        sheet = pd.read_csv(folder / V.TEMPLATE_FILE, encoding=V.ENCODING, keep_default_na=False)
        for old in folder.glob("prompt_part*.md"):
            old.unlink()
        for i, text in enumerate(build_prompts(sheet, header, examples), 1):
            (folder / f"prompt_part{i}.md").write_text(text, encoding="utf-8")
            print(f"{name}/prompt_part{i}.md: {len(text):,} characters")


# --------------------------------------------------------------------------- agreement (no rule scores)

def read_models(annotation_dir: Path = ANNOTATION_DIR) -> pd.DataFrame:
    models = pd.read_csv(annotation_dir / MODELS_FILE, dtype=str, keep_default_na=False)
    assert list(models.columns[:4]) == MODEL_COLUMNS, f"{MODELS_FILE} needs columns {MODEL_COLUMNS}"
    assert models["name"].is_unique and (models[MODEL_COLUMNS] != "").all().all(), f"{MODELS_FILE}: fill in every field"
    return models.set_index("name")


def read_answers(folder: Path, clause_ids, known_models=None) -> pd.DataFrame:
    """One column per model (``ai_<name>.csv``, the model's CSV as returned), index clause_id, scores 1-5.

    Checks every file: same ids as the sheet, whole scores 1-5, a valid ``favours``, and (if ``known_models``
    is given) that the model is recorded in models.csv.
    """
    paths = sorted(folder.glob(AI_GLOB))
    assert len(paths) >= MIN_MODELS, f"{folder.name}: {len(paths)} model files, need {MIN_MODELS}"
    scores = {}
    for path in paths:
        name = path.stem.removeprefix("ai_")
        assert known_models is None or name in known_models, f"{path.name}: add '{name}' to {MODELS_FILE}"
        answer = pd.read_csv(path, encoding=V.ENCODING, dtype=str, keep_default_na=False)
        answer.columns = answer.columns.str.strip().str.lower()
        answer = answer.set_index(answer["id"].str.strip())
        assert answer.index.is_unique and sorted(answer.index) == sorted(clause_ids), \
            f"{path.name}: clause ids differ from the sheet"
        score = pd.to_numeric(answer["score"].str.strip(), errors="coerce")
        bad = score.index[~score.isin(range(R.MIN_SCORE, R.MAX_SCORE + 1))].tolist()
        assert not bad, f"{path.name}: score must be a whole number 1-5, check {bad[:5]}"
        favours = answer["favours"].str.strip().str.lower()
        odd = favours.index[~favours.isin(FAVOURS)].tolist()
        assert not odd, f"{path.name}: favours must be one of {FAVOURS}, check {odd[:5]}"
        scores[name] = score.astype(int)
    return pd.DataFrame(scores).loc[list(clause_ids)]


def self_consistency(scores: pd.DataFrame, repeat_of: pd.Series) -> pd.DataFrame:
    """Per model, on the repeated clauses: share scored identically and mean absolute difference."""
    pairs = repeat_of.dropna()
    second, first = scores.loc[pairs.index], scores.loc[pairs.values].set_axis(pairs.index)
    return pd.DataFrame({"exact": (second == first).mean(), "mean_abs_diff": (second - first).abs().mean()})


def pairwise(scores: pd.DataFrame) -> pd.DataFrame:
    rows = [{"a": a, "b": b, "spearman": float(spearmanr(scores[a], scores[b])[0]),
             "weighted_kappa": RV.weighted_kappa(scores[a], scores[b])}
            for a, b in itertools.combinations(scores.columns, 2)]
    return pd.DataFrame(rows)


def cmd_agreement(args) -> None:
    folder = ANNOTATION_DIR / args.set
    template = pd.read_csv(folder / V.TEMPLATE_FILE, encoding=V.ENCODING, dtype=str)
    models = read_models()
    scores = read_answers(folder, template["clause_id"], models.index)
    out = OUTPUT_DIR / args.set
    out.mkdir(parents=True, exist_ok=True)
    summary = {"models": models.loc[scores.columns, MODEL_COLUMNS[1:]].to_dict("index")}
    if args.set == "tune":
        repeat_of = pd.read_csv(OUTPUT_DIR / "tune_key.csv").set_index("clause_id")["repeat_of"]
        summary["self_consistency"] = self_consistency(scores, repeat_of).round(3).to_dict("index")
        scores = scores.loc[repeat_of.index[repeat_of.isna()]]          # originals only from here on
    pairs = pairwise(scores)
    pairs.to_csv(out / "pairwise_agreement.csv", index=False)
    summary["mean_pairwise"] = pairs[["spearman", "weighted_kappa"]].mean().round(3).to_dict()
    scores.assign(consensus=scores.median(axis=1)).to_csv(out / "consensus.csv", index_label="clause_id")
    (out / "agreement.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


# --------------------------------------------------------------------------- apply (plan section 4)

def shrunk_weight(n: int, tune_mean: float, old_weight: int, k: int = PRIOR_STRENGTH) -> int:
    """round((n * tune mean + k * old weight) / (n + k)), halves rounded up, kept within 1-5."""
    value = (n * tune_mean + k * old_weight) / (n + k)
    return int(min(R.MAX_SCORE, max(R.MIN_SCORE, math.floor(value + 0.5))))


@contextmanager
def weights_set(weights: dict[str, int]):
    """Temporarily replace category weights in risk_rules (restored even on error)."""
    old = {c: R.RULES[c]["weight"] for c in weights}
    for c, w in weights.items():
        R.RULES[c]["weight"] = w
    try:
        yield
    finally:
        for c, w in old.items():
            R.RULES[c]["weight"] = w


def recalibrate(table: pd.DataFrame, reps: int = RV.N_BOOTSTRAP) -> dict:
    """Section 4 on a table of tune clauses (contract_id, category, evidence_text, consensus; one row each)."""
    per_cat = table.groupby("category")["consensus"].agg(["size", "mean"])
    weights = {}
    for category in sorted(R.RULES):
        old = R.RULES[category]["weight"]
        n, mean = (int(per_cat.loc[category, "size"]), float(per_cat.loc[category, "mean"])) \
            if category in per_cat.index else (0, float("nan"))
        weights[category] = {"old": old, "n": n, "tune_mean": None if n == 0 else round(mean, 3),
                             "new": old if n == 0 else shrunk_weight(n, mean, old)}
    new = {c: w["new"] for c, w in weights.items()}
    with weights_set(new):
        with_signals = np.array([R.score_clause(c, t)[0] for c, t in zip(table["category"], table["evidence_text"])])
    weight_only = table["category"].map(new).to_numpy(float)
    ref, groups = table["consensus"].to_numpy(float), table["contract_id"].reset_index(drop=True)

    def rho(x):
        return lambda i: float(spearmanr(x[i], ref[i])[0])

    diff = lambda i: rho(with_signals)(i) - rho(weight_only)(i)
    low, high = RV.cluster_bootstrap_interval(diff, groups, reps=reps)
    drop_signals = high < 0           # only if the whole interval favours weight-only
    return {"prior_strength_k": PRIOR_STRENGTH, "weights": weights,
            "spearman_vs_tune_consensus": {"v2_with_signals": rho(with_signals)(np.arange(len(table))),
                                           "v2_weight_only": rho(weight_only)(np.arange(len(table)))},
            "with_minus_weight_only": {"value": diff(np.arange(len(table))), "ci95": [low, high]},
            "decision": "drop the text signals" if drop_signals else "keep the text signals",
            "status": "proposal: not applied to risk_rules.py until the team freezes rules v2"}


def cmd_apply(args) -> None:
    from risk_validation_set import CUAD_JSON, build_clauses, load_gold_spans, read_ids

    consensus = pd.read_csv(OUTPUT_DIR / "tune" / "consensus.csv").set_index("clause_id")["consensus"]
    ids = read_ids(R.SPLITS_DIR / "tune_contracts.txt")
    tune = draw_tune(build_clauses(load_gold_spans(CUAD_JSON, ids))).set_index("clause_id")
    key = pd.read_csv(OUTPUT_DIR / "tune_key.csv").set_index("clause_id")
    assert tune["contract_id"].equals(key["contract_id"]), "tune sample no longer matches tune_key.csv"
    table = tune.loc[consensus.index].assign(consensus=consensus)
    result = recalibrate(table, reps=args.reps)
    (OUTPUT_DIR / "proposed_rules_v2.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


# --------------------------------------------------------------------------- evaluate (plan section 5, once)

def rule_scores(sample: pd.DataFrame, weights: dict[str, int] | None = None) -> np.ndarray:
    """Rule scores for ``sample`` (category, evidence_text) under ``weights`` (None = the weights in force)."""
    with weights_set(weights or {}):
        return np.array([R.score_clause(c, t)[0] for c, t in zip(sample["category"], sample["evidence_text"])])


def compare_versions(v1, v2, ref, groups: pd.Series, reps: int = RV.N_BOOTSTRAP) -> dict:
    """Spearman and weighted kappa of v1 and v2 against ``ref``, with contract-bootstrap intervals."""
    v1, v2, ref = (np.asarray(x, float) for x in (v1, v2, ref))
    groups = groups.reset_index(drop=True)
    every = np.arange(len(ref))
    rho = lambda x: (lambda i: float(spearmanr(x[i], ref[i])[0]))
    kap = lambda x: (lambda i: RV.weighted_kappa(x[i], ref[i]))
    out = {"n_clauses": len(ref), "n_contracts": int(groups.nunique())}
    for name, x in (("v1", v1), ("v2", v2)):
        out[name] = {"spearman": rho(x)(every), "spearman_ci95": RV.cluster_bootstrap_interval(rho(x), groups, reps=reps),
                     "weighted_kappa": kap(x)(every), "kappa_ci95": RV.cluster_bootstrap_interval(kap(x), groups, reps=reps),
                     "mean_score": float(x.mean())}
    diff = lambda i: rho(v2)(i) - rho(v1)(i)
    out["v2_minus_v1_spearman"] = {"value": diff(every), "ci95": RV.cluster_bootstrap_interval(diff, groups, reps=reps)}
    out["reference_mean_score"] = float(ref.mean())
    return out


def cmd_evaluate(args) -> None:
    import contract_level_checks as K
    import contract_scoring as C
    from demo_data import load_contract_texts
    from risk_validation_set import CUAD_JSON, load_gold_spans, read_ids

    out_path = OUTPUT_DIR / "evaluation_validation.json"
    assert args.force or not out_path.exists(), f"{out_path.name} exists: the evaluation runs once (plan section 5)"
    sample, _scores, _buckets, consensus = RV.load_reference()
    result = {"note": "Run once after rules v2 were frozen. The references are the #36 files (unverified source) "
                      "and three AI models; neither is legal judgment."}

    ref36 = consensus.loc[sample.index, "consensus_score"]
    result["vs_36_reference"] = compare_versions(rule_scores(sample, R.WEIGHTS_V1), rule_scores(sample), ref36,
                                                 sample["contract_id"], reps=args.reps)

    key = pd.read_csv(OUTPUT_DIR / "overlap_key.csv").set_index("clause_id")
    ai = pd.read_csv(OUTPUT_DIR / "overlap" / "consensus.csv").set_index("clause_id")
    overlap = sample.loc[key.loc[ai.index, "old_clause_id"]].set_index(ai.index)
    result["vs_ai_overlap"] = compare_versions(rule_scores(overlap, R.WEIGHTS_V1), rule_scores(overlap),
                                               ai["consensus"], overlap["contract_id"], reps=args.reps)
    old = ref36.loc[key.loc[ai.index, "old_clause_id"]].to_numpy()
    result["36_reference_vs_ai_overlap"] = {
        "spearman": float(spearmanr(old, ai["consensus"])[0]),
        "weighted_kappa": RV.weighted_kappa(old, ai["consensus"]),
        "mean_36": float(old.mean()), "mean_ai": float(ai["consensus"].mean())}

    def queue(weights):
        with weights_set(weights or {}):
            clauses, flags, _ = C.gold_clause_scores(["val_contracts.txt"])
            return C.triage(clauses, flags)["priority"].value_counts().reindex(C.PRIORITIES).fillna(0).astype(int)
    result["validation_priorities_gold_spans"] = {"v1": queue(R.WEIGHTS_V1).to_dict(), "v2": queue(None).to_dict()}

    ids = read_ids(R.SPLITS_DIR / "train_contracts.txt") + read_ids(R.SPLITS_DIR / "tune_contracts.txt")
    gold = load_gold_spans(CUAD_JSON, ids)[["contract_id", "category", "evidence_text"]]
    lengths = pd.Series({cid: len(t) for cid, t in load_contract_texts(ids).items()})
    confound = {}
    for name, weights in (("v1", R.WEIGHTS_V1), ("v2", None)):
        with weights_set(weights or {}):
            c = K.length_confound(gold, ids, lengths)
        confound[name] = {k: c[k] for k in ("spearman_points_vs_characters", "spearman_points_vs_categories_found",
                                            "priority_counts")}
    result["length_confound_train_tune_gold"] = confound

    out_path.write_text(json.dumps(result, indent=2, default=list) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, default=list))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("sample").set_defaults(func=cmd_sample)
    sub.add_parser("prompt").set_defaults(func=cmd_prompt)
    agree = sub.add_parser("agreement")
    agree.add_argument("--set", choices=SETS, default="tune")
    agree.set_defaults(func=cmd_agreement)
    apply = sub.add_parser("apply")
    apply.add_argument("--reps", type=int, default=RV.N_BOOTSTRAP)
    apply.set_defaults(func=cmd_apply)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--reps", type=int, default=RV.N_BOOTSTRAP)
    evaluate.add_argument("--force", action="store_true", help="overwrite an earlier evaluation (don't)")
    evaluate.set_defaults(func=cmd_evaluate)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
