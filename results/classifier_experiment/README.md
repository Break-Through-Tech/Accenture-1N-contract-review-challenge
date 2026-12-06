# Pre-registered classifier experiment: TF-IDF blend and cut-off rules

Plan, committed before anything was scored: `docs/classifier_experiment_plan.md`. Script:
`python notebooks/classifier_experiment.py` (tune cross-validation; about 20 s), then
`--score-validation` once. TF-IDF probabilities are cached here as parquet files (not committed; rebuilt
on demand).

## Decisions on tune (5-fold cross-validation over the 66 tune contracts, held-out scores pooled)

| Step | Comparison | Held-out difference (95% interval) | Decision |
|---|---|---|---|
| 1. Blend weight (macro AP) | choosing w by CV vs w = 0 | −0.003 (−0.017 to +0.013) | **No TF-IDF blend** |
| 2. Cut-off rule (macro F1) | `contract_best_f1` vs `chunk_best_f1` | +0.024 (+0.004 to +0.051) | **Adopt `contract_best_f1`** |
| | `contract_recall_80` vs `chunk_best_f1` | −0.001 (−0.028 to +0.036) | — |

- The blend helps no category enough to show: CV picked w = 0.5 in 4 of 5 folds, but held-out macro AP didn't
  improve.
- The recall-80 rule didn't hold its target out of sample (held-out micro recall 0.78), so it isn't better
  than either F1 rule.
- `contract_best_f1` helps most where chunk-level F1 put the cut-off in the wrong place for whole contracts
  (Source Code Escrow +0.33, Non-Compete +0.29, No-Solicit Of Customers +0.22, Liquidated Damages +0.10) and
  hurts a few (No-Solicit Of Employees −0.11, Price Restrictions −0.10, Irrevocable Or Perpetual License −0.09).
  Per category: `per_category_tune_cv.csv`. With 2–14 positive contracts per category, these are noisy.

## The one validation run (82 contracts, refitted on all tune)

| | Current (`chunk_best_f1`) | Adopted (`contract_best_f1`) |
|---|---|---|
| Macro F1 (40 categories) | 0.704 | 0.695 |
| Risk categories + Cap: macro F1 | 0.722 | 0.733 |
| Micro precision | 0.782 | 0.806 |
| Micro recall | 0.834 | 0.873 |
| Flags | 1,153 | 1,173 |

Adopted minus current macro F1: −0.009 (−0.027 to +0.030). **The tune gain in macro F1 did not replicate**;
the difference is within noise. Precision and recall over all flags both rose, so the change helps common
categories and is neutral to slightly negative on rare ones. Per the plan, nothing is changed after this run.

## Adopted into the pipeline (2026-12-05)

**No detectable macro-F1 difference on validation; adopted per protocol.** The validation interval contains the
tune estimate, so 82 contracts can neither confirm nor reject a gain this small. The rule also matches what the
tool does: it flags a contract by its best chunk, so cut-offs tuned for chunk-level F1 were tuned for something
else. A second opinion (an AI model) agreed; it also noted that with a correction for the two alternatives
tested, the tune interval's lower bound falls to about +0.001, so the true gain is likely smaller than +0.024.

`python notebooks/classifier_experiment.py --write-cutoffs` wrote the contract-level cut-offs to
`results/error_analysis/selected_thresholds.csv` (`threshold_ensemble_top2`); the earlier chunk-level ones are
kept as `threshold_ensemble_top2_chunk_f1`.

**Flags and evidence are now decided separately** (`evidence_span_extraction.mark_predicted`, used by the
saved, live and tune paths): a contract has the clause when its best chunk reaches the contract cut-off, which
is exactly what was evaluated; its evidence comes from the chunks at or above the chunk-level cut-off, or from
its best chunk alone. Without this, near-zero contract cut-offs for common categories (Anti-Assignment 0.016,
Document Name 0.032) would have pulled evidence from almost every chunk.

The test set's primary metric is now fixed separately: `docs/test_evaluation_plan.md`.

## Downstream effect, after regenerating (validation, reported only)

- **Per-category recall moved both ways in the risk categories.** Non-Compete 0.56 → 0.81, Insurance
  0.88 → 0.94; but Most Favored Nation 0.75 → 0.25 (4 positive contracts), Notice Period 0.81 → 0.69,
  Liquidated Damages 0.30 → 0.20, Renewal Term 0.95 → 0.86, Uncapped Liability 0.90 → 0.81. Precision rose in
  most of those. Risk-category macro recall: 0.76 → 0.72; micro recall over all flags: 0.84 → 0.87.
- **Queue:** 4 Review first, 65 Normal, 13 Low (was 6 / 67 / 9). Against the gold-span queue: Spearman 0.84
  (was 0.82), same priority 64 of 82 (was 66), gold Review-first found 4 of 11 with none extra (was 5 of 11
  with 1 extra).
- **"No limitation of liability" flag:** 4 of 35 false, 2 missed (was 5 of 38, none missed).
- **Confidence rates** (tune) were re-measured: unconfirmed with low probability is now 54% (was 42%),
  confirmed with low probability 80% (was 81%). Labels unchanged.

**Tension to note:** the cut-offs were chosen for F1, but the test set's primary metric
(`docs/test_evaluation_plan.md`, fixed afterwards) weights recall twice as much, and on validation the risk
categories lost recall. Nothing is changed because of this validation result; a cut-off rule aimed at the test
metric would need its own pre-registered round on tune.
