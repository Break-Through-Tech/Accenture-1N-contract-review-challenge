# Pre-registered final evaluation on the CUAD test set

**Written and committed on 2026-12-05, before anyone has opened, scored or looked at results on `test.json`.**
The test set is used **once**, for the final report, after everything in the pipeline is frozen. Nothing is
changed after it.

## Frozen before the test run

The classifier (`ensemble_top2`), its cut-offs (`results/error_analysis/selected_thresholds.csv`), the evidence
step, the risk rules (rules v2), the confidence labels and the contract priority rules, all as committed on the
day of the run. The commit hash is recorded with the results.

## Primary metric

**Contract-level macro F2 over the 14 risk categories** (the 13 risk-scored categories plus Cap On Liability):
for each category, a test contract has the clause if CUAD labels a span for it, and is flagged if its best chunk
reaches the category's cut-off; F2 weights recall twice as much as precision, because a missed clause never
reaches a reviewer, while a false flag costs a quick look.

Why not macro F1 over all categories (used in `docs/classifier_experiment_plan.md`): it weights the 27
categories that never reach the risk rules as much as the 14 that do, and it treats a missed clause and a false
flag as equally costly. This change was prompted by the validation results of that experiment, which is why it
is fixed now, for test, rather than applied to the decision already made.

## Reported alongside (not used to judge)

- Per risk category: recall, precision, F2, positive contracts, flags.
- Review load: flags per contract over the 14 categories.
- All 41 categories: contract-level macro AP and macro F1; chunk-level macro AP (for comparison with earlier
  work).
- The triage queue: priorities from the model vs from the gold spans of the same contracts (Spearman of risk
  points, same priority, gold Review-first contracts found).
- 95% intervals by resampling test contracts (1,000 resamples).

## Not done on test

No cut-off, weight, rule or threshold is fitted, chosen or compared on test. There are no risk-score annotations
for test, so rule agreement is not measured there.
