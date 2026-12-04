# Risk validation set results (issue #36)

Three annotators scored the 76 sampled gold clauses (`data/annotations/clause_sample.csv`) for how much each
needs a reviewer's attention (1–5) and gave a Low/Medium/High bucket. This folder holds their agreement, the
consensus, and where the rules (`notebooks/risk_rules.py`) disagree with it. #37 builds the full validation and
sensitivity analysis on top of this.

Reproduce from the repository root (rule buckets use the #34 cutoffs: Low ≤ 2, Medium 3, High ≥ 4):

    python notebooks/risk_validation_set.py analyze --medium-from 3 --high-from 4

Once #50 is merged, those cutoffs are the default and the flags can be dropped.

## ⚠️ Read before citing these numbers

- **The annotators are anonymous, and Claude Code couldn't verify where their files came from.** The files are
  `annotator_balanced.csv`, `annotator_cautious_counsel.csv` and `annotator_commercial_ops.csv`, all received on
  2026-12-01.
- **Their scores closely track the AI reference file** (`data/annotations/ai_reference_claude.csv`, written
  earlier the same day by Claude and **not** part of the consensus). Each annotator is within 1 point of it on
  96–100% of clauses, and their notes often paraphrase its notes. Details are in `provenance_check.csv`. Treat the
  consensus as possibly not independent of that AI file until someone confirms how the annotations were made.
- **Nobody involved is a lawyer.** Agreement shows consistency with the annotators, not legal correctness.

## Inter-annotator agreement (`agreement_summary.json`, `pairwise_agreement.csv`)

| Measure | Value |
|---|---|
| Annotators × clauses | 3 × 76 |
| Mean pairwise Spearman (scores) | 0.869 |
| Mean pairwise Cohen's kappa (buckets) | 0.371 |
| Fleiss' kappa (buckets) | 0.344 |
| Clauses where all three chose the same bucket | 28 of 76 |
| Consensus buckets | Low 36, Medium 24, High 16 |
| Bucket ties to settle (#53) | None |

The annotators rank clauses almost the same way (Spearman 0.87) but sit at different levels: `cautious_counsel`
scores higher than the others and `commercial_ops` lower, which drags bucket agreement down (kappa 0.34).

## Rules vs. consensus (preview for #37)

*Snapshot from when these files were written. R14's misfire below has since been fixed in the rules (it now
scores 1, not 3); see `results/rule_validation/README.md` for current numbers. The files here weren't
regenerated, because that would erase the `kind` and `note` columns in `disagreements.csv`.*

| Measure | Value |
|---|---|
| Spearman, rule score vs. consensus median | 0.303 |
| Same bucket | 31 of 76 (41%) |
| Mean gap (rule − consensus) | +0.5 points |
| Disagreements (gap of 2+ points or a different bucket) | 45, in `disagreements.csv` |

The rules score higher than the annotators on average. They put 16 clauses in High that the consensus calls Low.

**Draft notes on all 45 disagreements** are in `disagreements.csv` (`kind` and `note` columns). They're written
by Claude from each rule's reasons and the clause text, marked `[draft, Claude]`, and need team review.

| Kind | Count | What it means | Examples |
|---|---|---|---|
| weight | 16 | No signal fired, and the category's base weight alone was too high for a narrow or protective clause | R76, R58, R37 (Uncapped Liability exclusions), R19, R11 |
| missing signal | 14 | The clause has a feature the rules don't check: mutual, a short exit, a time limit, a missing audit limit | R45, R08, R26, R69, R70 |
| misfire | 9 | A signal fired on the wrong reading, mostly negation or context | R14 ("shall **not** be deemed a penalty"), R13 ("**no** exclusivity"), R09 (renewal needs both parties' agreement), R34 (background IP is **excluded**) |
| judgment | 6 | Reasonable people could differ | R04, R15, R39 |

## Weights vs. annotators by category (`category_summary.csv`)

The categories where annotators score furthest **below** the table weight, which are candidates to lower:
Uncapped Liability (−2.2), Exclusivity (−1.7), IP Ownership Assignment (−1.3), Non-Compete (−1.0),
Renewal Term (−1.0). Furthest **above**: Notice Period To Terminate Renewal (+0.7), Anti-Assignment (+0.5),
Liquidated Damages (+0.5). With 4–6 clauses per category and the provenance caveat above, treat these as
directions to check, not settled changes.

## Files

| File | What it is |
|---|---|
| `agreement_summary.json` | Agreement numbers and consensus bucket counts |
| `pairwise_agreement.csv` | Spearman, Cohen's kappa and exact matches for each annotator pair |
| `consensus.csv` | Every annotator's score and bucket per clause, median score, majority bucket |
| `rules_on_sample.csv` | Consensus next to the rule score, bucket and reasons |
| `disagreements.csv` | The 45 disagreements, with draft `kind` and `note` |
| `category_summary.csv` | Table weight vs. mean rule score vs. mean consensus score per category |
| `provenance_check.csv` | Each annotator's overlap with the AI reference file |
