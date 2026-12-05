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
