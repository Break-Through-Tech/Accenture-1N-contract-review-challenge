# Pre-registered final evaluation on the CUAD test set

**Written and committed on 2026-12-05, before anyone has opened, scored or looked at results on `test.json`.**
The test set is used **once**, for the final report, after everything in the pipeline is frozen. Nothing is
changed after it.

## Frozen before the test run

The classifier (`ensemble_top2`), its cut-offs (`results/error_analysis/selected_thresholds.csv`), the evidence
step, the risk rules (rules v2), the confidence labels and the contract priority rules, all as committed on the
day of the run. The commit hash is recorded with the results.

## How it is run

`notebooks/test_run.py`, committed before any test run, in two stages, each refusing to run twice or on
uncommitted code, and each recording the commit hash:

1. `python notebooks/test_run.py predict --model-root <folder with the fine-tuned runs>` (Colab, with the
   weights): the frozen pipeline runs live on all 102 test contracts. Only contract text is read.
2. `python notebooks/test_run.py evaluate` (no GPU): test labels are read for the first time and the metrics
   below are computed. Results go to `results/test_run/`.

Push the repository before stage 1, so the plan and frozen code carry an outside timestamp.

## Primary metric

**Contract-level macro F2 over the 13 risk-scored categories** (amended; see Deviations): for each category, a
test contract has the clause if CUAD labels a span for it, and is flagged if its best chunk reaches the
category's cut-off; F2 weights recall twice as much as precision, because a missed clause never reaches a
reviewer, while a false flag costs a quick look.

**Secondary, declared in the original plan:** the same macro F2 over 14 categories (the 13 plus Cap On
Liability), reported next to the primary.

Why not macro F1 over all categories (used in `docs/classifier_experiment_plan.md`): it weights the 27
categories that never reach the risk rules as much as the 14 that do, and it treats a missed clause and a false
flag as equally costly. This change was prompted by the validation results of that experiment, which is why it
is fixed now, for test, rather than applied to the decision already made.

## Reported alongside (not used to judge)

- **The two "not found" warnings, as warnings:** for "No limitation of liability found — check", precision and
  recall of the warning itself (a contract really lacks a cap in CUAD's labels). "Renewal found but no notice
  period" isn't raised from model output (dropped on tune, `notebooks/clause_confidence.py`), so it is reported
  for gold-span scoring only.
- Per risk category: recall, precision, F2, positive contracts, flags.
- Review load: flags per contract over the 14 categories.
- All 41 categories: contract-level macro AP and macro F1; chunk-level macro AP (for comparison with earlier
  work).
- The triage queue: priorities from the model vs from the gold spans of the same contracts (Spearman of risk
  points, same priority, gold Review-first contracts found).
- 95% intervals by resampling test contracts (1,000 resamples).

## Deviations from this plan (recorded before the test set was opened)

**2026-12-05, after round 2 of the cut-off experiment (`results/classifier_experiment/round2/`).**

- **What the plan said:** primary metric = macro F2 over 14 categories including Cap On Liability, and round 2
  chose F2 cut-offs for those 14.
- **What changed:** the primary metric is macro F2 over the 13 risk-scored categories (the 14-category F2 stays as
  a secondary). Cap On Liability keeps its round-1 (F1) cut-off instead of its F2 cut-off.
- **Why:** Cap On Liability isn't risk-scored; its role is the warning raised when **no** cap is found
  (`risk_rules.missing_clause_flags`). Its costly error is a false presence, which silences the warning, so
  weighting the recall of its presence works against its purpose. This follows from the design as written
  before round 2, and the same change would be made whatever the numbers showed.
- **How it was found:** by reasoning about costs on reading round 2's new cut-offs (Cap On Liability fell from
  0.20 to 0.049), not from validation results. Cap On Liability's validation numbers under the round-2 cut-offs
  were not looked at before this amendment was committed. It could have been caught before round 2; it is a
  deviation, not a refinement.
- **Not changed:** Notice Period To Terminate Renewal also feeds a warning (renewal without a notice period),
  but that warning isn't raised from model output, so its F2 cut-off can't silence it; and missing a notice
  period has a real cost of its own. A cut-off chosen for the warning's own cost (which would sit *above* the
  F1 value for Cap On Liability) is future work, not tuned now.

## Not done on test

No cut-off, weight, rule or threshold is fitted, chosen or compared on test. There are no risk-score annotations
for test, so rule agreement is not measured there.
