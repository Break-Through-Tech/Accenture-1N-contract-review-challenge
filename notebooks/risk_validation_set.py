"""Team-annotated risk validation set (issue #36).

CUAD has no risk labels and we have no advisor rankings, so several teammates score the same clauses
by hand, blind to the rules. Their agreement is the ceiling for how well the rules can agree, and their
consensus is the reference that #37 validates the rules against.

Two steps, both run from the repository root:

    python notebooks/risk_validation_set.py sample     # once: draw the clauses to annotate
    python notebooks/risk_validation_set.py analyze    # after 3+ annotator files are in data/annotations/

``sample`` draws gold CUAD clauses from the 82 validation contracts (never test.json), up to
PER_CATEGORY per risk-scored category, and writes them without any rule scores:

- data/annotations/clause_sample.csv        the clauses (clause_id, contract_id, category, evidence_text)
- data/annotations/annotation_template.csv  the same plus empty risk_score / bucket / notes columns

Each annotator copies the template to data/annotations/annotator_<name>.csv and fills it in, following
docs/risk_annotation_guide.md.

``analyze`` checks every annotator file, then writes to results/risk_validation/:

- agreement_summary.json     inter-annotator agreement (pairwise Spearman on scores, Cohen's and Fleiss'
                             kappa on buckets), number of annotators and clauses
- pairwise_agreement.csv     Spearman and Cohen's kappa for every annotator pair
- consensus.csv              per clause: every annotator's score and bucket, median score, majority bucket
- rules_on_sample.csv        consensus next to the rule score and reasons (risk_rules.score_clause)
- disagreements.csv          clauses where rules and consensus differ, with an empty note column to fill in
- category_summary.csv       per category: table weight, mean rule score, mean consensus score

A clause is a contract's gold spans for one category joined into one text, the same unit that
risk_rules.score_contracts scores. Gold spans are cleaned with cuad_cleaning exactly like
chunking_util.build_clean_df, but read straight from the JSON so this script needs neither the
data/processed/ parquet files nor the transformers package.

Rule buckets need the Low/Medium/High cutoffs from #34. Until they exist, pass them by hand
(--medium-from 3 --high-from 4) or leave them out and only scores are compared.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import risk_rules as R
from cuad_cleaning import build_reverse_map, clean_text_with_map, relocate_answer

REPO_DIR = Path(__file__).resolve().parent.parent
CUAD_JSON = REPO_DIR / "data" / "cuad" / "train_separate_questions.json"
VAL_IDS = REPO_DIR / "data" / "splits" / "val_contracts.txt"
ANNOTATION_DIR = REPO_DIR / "data" / "annotations"
OUTPUT_DIR = REPO_DIR / "results" / "risk_validation"

SAMPLE_FILE = "clause_sample.csv"
TEMPLATE_FILE = "annotation_template.csv"
TIE_FILE = "tie_resolutions.csv"     # optional: clause_id, bucket, note for majority-bucket ties
ANNOTATOR_GLOB = "annotator_*.csv"
ENCODING = "utf-8-sig"               # opens cleanly in Excel; reading it also accepts files without a BOM

PER_CATEGORY = 6                     # clauses per risk-scored category (all of them if a category has fewer)
SEED = 0
MIN_ANNOTATORS = 3                   # issue #36: "3+ teammates annotate independently"
BUCKETS = ("Low", "Medium", "High")
SCORES = (1, 2, 3, 4, 5)
SCORE_GAP = 2                        # rule and consensus scores this far apart count as a disagreement
SNIPPET_CHARS = 300

SAMPLE_COLUMNS = ["clause_id", "contract_id", "category", "evidence_text"]
ANNOTATION_COLUMNS = ["risk_score", "bucket", "notes"]


# --------------------------------------------------------------------------- gold clauses

def read_ids(path: Path) -> list[str]:
    ids = [x for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(ids) == len(set(ids)), f"duplicate contract ids in {path}"
    return ids


def load_gold_spans(json_path: Path, contract_ids) -> pd.DataFrame:
    """Gold answer spans for ``contract_ids``, cleaned like chunking_util.build_clean_df.

    One row per span: contract_id, category, evidence_text, annotation_start (offset in the cleaned text).
    """
    wanted = set(contract_ids)
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    rows, seen = [], set()
    for doc in raw["data"]:
        title = doc["title"]
        if title not in wanted:
            continue
        seen.add(title)
        for paragraph in doc["paragraphs"]:
            text, clean_to_raw = clean_text_with_map(paragraph["context"])
            reverse = {title: build_reverse_map(len(paragraph["context"]), clean_to_raw, len(text))}
            for qa in paragraph["qas"]:
                category = qa["question"].split('related to "', 1)[1].split('"', 1)[0]
                for answer in qa["answers"]:
                    row = {"title": title, "text": text, "is_impossible": False,
                           "answer_start": answer["answer_start"], "answer_text": answer["text"]}
                    moved = relocate_answer(row, reverse)
                    rows.append({"contract_id": title, "category": category,
                                 "evidence_text": moved["annotation_text"],
                                 "annotation_start": int(moved["annotation_start"])})
    missing = wanted - seen
    assert not missing, f"{len(missing)} contracts not in {json_path.name}, e.g. {sorted(missing)[:3]}"
    spans = pd.DataFrame(rows, columns=["contract_id", "category", "evidence_text", "annotation_start"])
    unknown = set(spans["category"]) - R.ALL_CATEGORIES
    assert not unknown, f"categories risk_rules does not know: {sorted(unknown)}"
    assert spans["evidence_text"].str.strip().astype(bool).all(), "empty gold span after cleaning"
    return spans


def build_clauses(spans: pd.DataFrame) -> pd.DataFrame:
    """Join each contract's spans for one risk-scored category into one clause (as score_contracts does).

    Cap On Liability is left out: the rules give it flags only, no score to compare.
    """
    scored = spans[spans["category"].isin(R.RULES)]
    scored = scored.sort_values(["contract_id", "category", "annotation_start"])
    clauses = (scored.groupby(["contract_id", "category"], sort=True)["evidence_text"]
               .agg(R.JOINER.join).reset_index())
    return clauses


def draw_sample(clauses: pd.DataFrame, per_category: int = PER_CATEGORY, seed: int = SEED) -> pd.DataFrame:
    """Up to ``per_category`` clauses per category, at most one per contract and category, in shuffled order.

    The order is shuffled so annotators don't score one category as a block. Reproducible for a fixed seed.
    """
    rng = random.Random(seed)
    picked = []
    for category in sorted(clauses["category"].unique()):
        rows = clauses[clauses["category"] == category].to_dict("records")
        picked.extend(rng.sample(rows, min(per_category, len(rows))))
    rng.shuffle(picked)
    sample = pd.DataFrame(picked)
    sample.insert(0, "clause_id", [f"R{i:02d}" for i in range(1, len(sample) + 1)])
    assert not sample.duplicated(["contract_id", "category"]).any()
    return sample[SAMPLE_COLUMNS]


def write_sample(sample: pd.DataFrame, annotation_dir: Path, force: bool = False) -> None:
    """Write the sample and the blank template. Refuses to redraw once anyone has started annotating."""
    annotation_dir.mkdir(parents=True, exist_ok=True)
    started = sorted(p.name for p in annotation_dir.glob(ANNOTATOR_GLOB))
    assert not started, f"annotations already exist ({', '.join(started)}); redrawing would invalidate them"
    assert force or not (annotation_dir / SAMPLE_FILE).exists(), \
        f"{SAMPLE_FILE} already exists; pass --force to redraw (only before anyone annotates)"
    sample.to_csv(annotation_dir / SAMPLE_FILE, index=False, encoding=ENCODING)
    template = sample.assign(**{c: "" for c in ANNOTATION_COLUMNS})
    template.to_csv(annotation_dir / TEMPLATE_FILE, index=False, encoding=ENCODING)


# --------------------------------------------------------------------------- annotations

def read_sample(annotation_dir: Path) -> pd.DataFrame:
    sample = pd.read_csv(annotation_dir / SAMPLE_FILE, encoding=ENCODING, keep_default_na=False)
    assert list(sample.columns) == SAMPLE_COLUMNS, f"unexpected columns in {SAMPLE_FILE}: {list(sample.columns)}"
    assert sample["clause_id"].is_unique
    # a few clauses contain line breaks; git (core.autocrlf) or Excel can turn them into \r\n on Windows
    sample["evidence_text"] = sample["evidence_text"].str.replace("\r\n", "\n", regex=False)
    return sample


def read_annotation(path: Path, clause_ids) -> pd.DataFrame:
    """One annotator's file, checked loudly: every clause once, score 1-5, bucket Low/Medium/High."""
    ann = pd.read_csv(path, encoding=ENCODING, dtype=str, keep_default_na=False)
    for column in ("clause_id", "risk_score", "bucket"):
        assert column in ann.columns, f"{path.name}: missing column {column!r}"
    ann = ann[["clause_id", "risk_score", "bucket"]].apply(lambda s: s.str.strip())
    assert ann["clause_id"].is_unique, f"{path.name}: a clause_id appears more than once"
    missing = set(clause_ids) - set(ann["clause_id"])
    extra = set(ann["clause_id"]) - set(clause_ids)
    assert not missing, f"{path.name}: {len(missing)} clauses not annotated, e.g. {sorted(missing)[:5]}"
    assert not extra, f"{path.name}: clause ids not in the sample: {sorted(extra)[:5]}"
    bad_score = ann[~ann["risk_score"].isin([str(s) for s in SCORES])]
    assert bad_score.empty, f"{path.name}: risk_score must be 1-5, got {bad_score.head().to_dict('records')}"
    ann["bucket"] = ann["bucket"].str.capitalize()
    bad_bucket = ann[~ann["bucket"].isin(BUCKETS)]
    assert bad_bucket.empty, f"{path.name}: bucket must be one of {BUCKETS}, got {bad_bucket.head().to_dict('records')}"
    ann["risk_score"] = ann["risk_score"].astype(int)
    return ann.set_index("clause_id").loc[list(clause_ids)]


def read_annotations(annotation_dir: Path, clause_ids, min_annotators: int = MIN_ANNOTATORS):
    """Returns (scores, buckets): DataFrames indexed by clause_id with one column per annotator."""
    paths = sorted(annotation_dir.glob(ANNOTATOR_GLOB))
    assert len(paths) >= min_annotators, \
        f"need {min_annotators}+ annotator files ({ANNOTATOR_GLOB}) in {annotation_dir}, found {len(paths)}"
    scores, buckets = {}, {}
    for path in paths:
        name = path.stem.removeprefix("annotator_")
        ann = read_annotation(path, clause_ids)
        scores[name], buckets[name] = ann["risk_score"], ann["bucket"]
    return pd.DataFrame(scores), pd.DataFrame(buckets)


# --------------------------------------------------------------------------- agreement

def cohen_kappa(a, b, labels=BUCKETS) -> float:
    """Unweighted Cohen's kappa between two raters. NaN when chance agreement is 1 (both constant, same label)."""
    a, b = np.asarray(a), np.asarray(b)
    assert len(a) == len(b) and len(a) > 0
    observed = float(np.mean(a == b))
    expected = sum(float(np.mean(a == lab)) * float(np.mean(b == lab)) for lab in labels)
    return float("nan") if expected == 1 else (observed - expected) / (1 - expected)


def fleiss_kappa(ratings: pd.DataFrame, labels=BUCKETS) -> float:
    """Fleiss' kappa for a clauses x annotators table of labels (every clause rated by every annotator)."""
    counts = np.stack([(ratings == lab).sum(axis=1).to_numpy() for lab in labels], axis=1).astype(float)
    n = ratings.shape[1]
    assert n >= 2 and (counts.sum(axis=1) == n).all(), "every clause needs a valid label from every annotator"
    per_item = ((counts ** 2).sum(axis=1) - n) / (n * (n - 1))
    p_bar = per_item.mean()
    p_labels = counts.sum(axis=0) / counts.sum()
    p_expected = float((p_labels ** 2).sum())
    return float("nan") if p_expected == 1 else float((p_bar - p_expected) / (1 - p_expected))


def spearman(a, b) -> float:
    """Spearman rank correlation; NaN (not an error) when one side is constant."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def pairwise_agreement(scores: pd.DataFrame, buckets: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for x, y in itertools.combinations(scores.columns, 2):
        rows.append({"annotator_a": x, "annotator_b": y,
                     "spearman_score": spearman(scores[x], scores[y]),
                     "cohen_kappa_bucket": cohen_kappa(buckets[x], buckets[y]),
                     "exact_bucket_match": float((buckets[x] == buckets[y]).mean()),
                     "exact_score_match": float((scores[x] == scores[y]).mean())})
    return pd.DataFrame(rows)


def majority_bucket(row: pd.Series) -> str | None:
    """Most common bucket, or None when two buckets tie for most votes."""
    counts = row.value_counts()
    return None if (counts == counts.iloc[0]).sum() > 1 else counts.index[0]


def build_consensus(scores: pd.DataFrame, buckets: pd.DataFrame, ties: pd.DataFrame | None = None) -> pd.DataFrame:
    """Median score and majority bucket per clause. Ties are resolved only from ``ties`` (team decision)."""
    consensus = pd.DataFrame(index=scores.index)
    for name in scores.columns:
        consensus[f"score_{name}"] = scores[name]
        consensus[f"bucket_{name}"] = buckets[name]
    consensus["consensus_score"] = scores.median(axis=1)
    consensus["score_spread"] = scores.max(axis=1) - scores.min(axis=1)
    consensus["consensus_bucket"] = buckets.apply(majority_bucket, axis=1)
    consensus["bucket_source"] = np.where(consensus["consensus_bucket"].isna(), "unresolved tie", "majority")
    if ties is not None and len(ties):
        assert {"clause_id", "bucket"} <= set(ties.columns), f"{TIE_FILE} needs clause_id and bucket columns"
        ties = ties.set_index("clause_id")
        not_ties = set(ties.index) - set(consensus.index[consensus["consensus_bucket"].isna()])
        assert not not_ties, f"{TIE_FILE} lists clauses that are not ties: {sorted(not_ties)}"
        assert ties["bucket"].isin(BUCKETS).all(), f"{TIE_FILE}: bucket must be one of {BUCKETS}"
        consensus.loc[ties.index, "consensus_bucket"] = ties["bucket"]
        consensus.loc[ties.index, "bucket_source"] = "team decision"
    return consensus


# --------------------------------------------------------------------------- rules vs consensus

def rule_bucket(score: float, medium_from: float | None, high_from: float | None) -> str | None:
    if medium_from is None:
        return None
    return "High" if score >= high_from else "Medium" if score >= medium_from else "Low"


def rules_on_sample(sample: pd.DataFrame, consensus: pd.DataFrame,
                    medium_from: float | None = None, high_from: float | None = None) -> pd.DataFrame:
    assert (medium_from is None) == (high_from is None), "give both --medium-from and --high-from, or neither"
    assert medium_from is None or medium_from < high_from, "--medium-from must be below --high-from"
    rows = []
    for c in sample.itertuples(index=False):
        score, reasons = R.score_clause(c.category, c.evidence_text)
        rows.append({"clause_id": c.clause_id, "rule_weight": R.RULES[c.category]["weight"],
                     "rule_score": score, "rule_bucket": rule_bucket(score, medium_from, high_from),
                     "rule_reasons": " | ".join(reasons)})
    rules = pd.DataFrame(rows).set_index("clause_id")
    out = sample.set_index("clause_id")[["contract_id", "category"]].join(rules)
    out = out.join(consensus[["consensus_score", "score_spread", "consensus_bucket", "bucket_source"]])
    out["score_gap"] = out["rule_score"] - out["consensus_score"]
    out = out.join(sample.set_index("clause_id")["evidence_text"])
    return out


def disagreements(table: pd.DataFrame, gap: float = SCORE_GAP) -> pd.DataFrame:
    """Clauses where the rule score is ``gap``+ points from consensus, or the buckets differ (when known)."""
    far = table["score_gap"].abs() >= gap
    has_buckets = table["rule_bucket"].notna() & table["consensus_bucket"].notna()
    bucket_differs = has_buckets & (table["rule_bucket"] != table["consensus_bucket"])
    out = table[far | bucket_differs].copy()
    out["why_flagged"] = np.where(far[out.index] & bucket_differs[out.index], "score gap and bucket",
                                  np.where(far[out.index], "score gap", "bucket"))
    out["evidence_snippet"] = out["evidence_text"].str.slice(0, SNIPPET_CHARS)
    out["note"] = ""   # the team fills this in: rule wrong, annotators wrong, or a judgment call?
    out = out.drop(columns="evidence_text")
    return out.reindex(out["score_gap"].abs().sort_values(ascending=False).index)


def category_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Do annotators rank a category higher or lower than its weight? (docs/risk_factors.md, weights section)"""
    summary = table.groupby("category").agg(n_clauses=("rule_score", "size"), table_weight=("rule_weight", "first"),
                                            mean_rule_score=("rule_score", "mean"),
                                            mean_consensus_score=("consensus_score", "mean"))
    summary["consensus_minus_weight"] = summary["mean_consensus_score"] - summary["table_weight"]
    return summary.sort_values("consensus_minus_weight").reset_index()


def summarize(scores: pd.DataFrame, buckets: pd.DataFrame, pairs: pd.DataFrame, consensus: pd.DataFrame) -> dict:
    return {
        "n_annotators": scores.shape[1],
        "annotators": list(scores.columns),
        "n_clauses": scores.shape[0],
        "mean_pairwise_spearman_score": float(pairs["spearman_score"].mean()),
        "mean_pairwise_cohen_kappa_bucket": float(pairs["cohen_kappa_bucket"].mean()),
        "fleiss_kappa_bucket": fleiss_kappa(buckets),
        "mean_pairwise_exact_bucket_match": float(pairs["exact_bucket_match"].mean()),
        "clauses_all_annotators_same_bucket": int((buckets.nunique(axis=1) == 1).sum()),
        "consensus_bucket_counts": consensus["consensus_bucket"].value_counts().to_dict(),
        "unresolved_bucket_ties": consensus.index[consensus["bucket_source"] == "unresolved tie"].tolist(),
    }


# --------------------------------------------------------------------------- commands

def cmd_sample(args) -> None:
    ids = read_ids(args.val_ids)
    spans = load_gold_spans(args.cuad_json, ids)
    clauses = build_clauses(spans)
    sample = draw_sample(clauses, args.per_category, args.seed)
    write_sample(sample, args.annotation_dir, args.force)
    counts = sample["category"].value_counts().sort_index()
    print(f"{len(ids)} validation contracts, {len(clauses)} risk-scored gold clauses")
    print(f"sampled {len(sample)} clauses from {sample['contract_id'].nunique()} contracts -> {args.annotation_dir}")
    print(counts.to_string())


def cmd_analyze(args) -> None:
    sample = read_sample(args.annotation_dir)
    scores, buckets = read_annotations(args.annotation_dir, sample["clause_id"], args.min_annotators)
    tie_path = args.annotation_dir / TIE_FILE
    ties = pd.read_csv(tie_path, encoding=ENCODING, dtype=str) if tie_path.exists() else None
    pairs = pairwise_agreement(scores, buckets)
    consensus = build_consensus(scores, buckets, ties)
    table = rules_on_sample(sample, consensus, args.medium_from, args.high_from)
    summary = summarize(scores, buckets, pairs, consensus)
    summary["rule_buckets"] = ("not compared: cutoffs from #34 not given" if args.medium_from is None
                               else {"medium_from": args.medium_from, "high_from": args.high_from})

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "agreement_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pairs.to_csv(out / "pairwise_agreement.csv", index=False)
    consensus.reset_index().to_csv(out / "consensus.csv", index=False)
    table.reset_index().to_csv(out / "rules_on_sample.csv", index=False)
    disagreements(table, args.score_gap).reset_index().to_csv(out / "disagreements.csv", index=False)
    category_summary(table).to_csv(out / "category_summary.csv", index=False)

    print(json.dumps(summary, indent=2))
    if summary["unresolved_bucket_ties"]:
        print(f"\n{len(summary['unresolved_bucket_ties'])} bucket ties need a team decision: add them to "
              f"{tie_path.relative_to(REPO_DIR)} (clause_id, bucket, note) and rerun.")
    print(f"\nwrote results to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotation-dir", type=Path, default=ANNOTATION_DIR)
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("sample", help="draw the clauses to annotate")
    s.add_argument("--cuad-json", type=Path, default=CUAD_JSON)
    s.add_argument("--val-ids", type=Path, default=VAL_IDS)
    s.add_argument("--per-category", type=int, default=PER_CATEGORY)
    s.add_argument("--seed", type=int, default=SEED)
    s.add_argument("--force", action="store_true", help="redraw an existing sample (only before annotating)")
    s.set_defaults(func=cmd_sample)

    a = sub.add_parser("analyze", help="agreement, consensus and rules-vs-consensus disagreements")
    a.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    a.add_argument("--min-annotators", type=int, default=MIN_ANNOTATORS)
    a.add_argument("--medium-from", type=float, help="rule score at which Medium starts (from #34)")
    a.add_argument("--high-from", type=float, help="rule score at which High starts (from #34)")
    a.add_argument("--score-gap", type=float, default=SCORE_GAP)
    a.set_defaults(func=cmd_analyze)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
