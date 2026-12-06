# Round 2: F2 cut-offs for the risk categories (last tuning before test)

Plan: `docs/classifier_experiment_plan.md`, "Round 2", committed before scoring. Script:
`python notebooks/cutoff_round2.py` (tune), `--score-validation` (once), `--write-cutoffs`.

| | Tune, held-out (66) | | Validation, once (82) | |
|---|---|---|---|---|
| | Round-1 cut-offs | F2 cut-offs | Round-1 cut-offs | F2 cut-offs |
| Risk categories (14): macro F2 | 0.733 | **0.807** | 0.723 | 0.751 |
| Risk categories: macro recall | 0.739 | 0.867 | 0.720 | 0.811 |
| Risk categories: macro precision | 0.787 | 0.656 | 0.797 | 0.679 |
| Risk flags per contract | 4.7 | 6.1 | 4.4 | 6.0 |
| All categories: macro F1 | 0.676 | 0.679 | 0.695 | 0.683 |

F2 minus round-1, risk macro F2: tune **+0.073 (+0.013 to +0.125)**, so adopted per the plan; validation
+0.027 (−0.013 to +0.067), same direction, inconclusive. The 27 other categories keep their round-1 cut-offs.
`selected_thresholds.csv` keeps the round-1 values as `threshold_ensemble_top2_round1`.

**Design flaw found after the run:** Cap On Liability was included in the F2 set, but its costly error is the
opposite of the others: the pipeline warns when a cap is *absent*, so a lower cut-off (0.20 → 0.049) means
fewer "No limitation of liability found" warnings, i.e. more missed warnings. See the follow-up decision.

**Follow-up (deviation, recorded in `docs/test_evaluation_plan.md`):** Cap On Liability keeps its round-1 cut-off
(0.20); the other 13 risk categories use their F2 cut-offs. The test set's primary metric is now macro F2 over
the 13 risk-scored categories, with the original 14-category F2 as a declared secondary. This was decided
from the warning's cost before Cap On Liability's validation numbers under the round-2 cut-offs were looked at;
a second opinion (an AI model) agreed. Notice Period To Terminate Renewal is unchanged: the warning it feeds
isn't raised from model output.

## Frozen state, after regenerating (validation, reported only)

Queue: 7 Review first, 66 Normal, 9 Low. Against the gold-span queue: Spearman 0.83, same priority 67 of 82,
gold Review-first found 6 of 11 with 1 extra. "No limitation of liability" warning: 4 of 35 false, 2 missed
(unchanged by round 2, as Cap On Liability kept its cut-off). Confidence rates on tune were re-measured:
unconfirmed with low probability 45% (301 clauses), confirmed with low probability 79% (73). **The pipeline
is now frozen for the test run** (`docs/test_evaluation_plan.md`).
