# Risk rules: sample outputs (issue #33)

Made by `python notebooks/risk_rules.py`, which scores the **gold** CUAD answer spans of the 260 train
contracts with the rules in `notebooks/risk_rules.py`. The rules come from the table in `docs/risk_factors.md`.

| File | What it shows |
|---|---|
| `sample_contract_flags.csv` | 5 contracts: number of risk clauses, top score and category, and "Not found — check" flags |
| `sample_clause_scores.csv` | Every risk clause in those 5 contracts: weight, score, reasons, and the evidence text |
| `signals_fired.csv` | For every rule and signal: how many of the 1,178 train clauses it fired on |

The 5 contracts were picked so that, together, they show all 13 scored rules, the Cap On Liability
flag-only rule and both "Not found — check" flags. Each clause row lists every reason behind its score.

**How a score is made:** start from the table weight. Add 1 for each "riskier when" signal and subtract 1
for each "less risky when" signal. The net change is limited to ±2 and the score stays within 1–5. Cap On
Liability gets score 0 with flags, because a cap is protective. Missing clauses only get flags, never
a score. A model probability below 0.5 adds a "confirm this clause" reason but doesn't change the score.

**Signals that never fire on gold train/tune spans:** Uncapped Liability "super cap", Change Of Control
"clawback / accelerated payment", Liquidated Damages "large fixed amount ($1M+)" and Cap On Liability
"service credits". They are in the table, so they're kept. The unit tests check each one on an example
sentence (`notebooks/test_risk_rules.py`).

**Known limits:** signals are keyword patterns, so they can't tell which party a clause favours, and
"Not found" may mean the model missed a clause. Weights and signals are the team's starting proposal,
to be checked against the hand-scored validation set (#36, #37).

## Risk bucket cutoffs (issue #34)

`python notebooks/risk_bucket_analysis.py` scores the gold spans from the internal train/tune/validation
splits directly from the tracked CUAD JSON, compares score-meaning cutoffs with nearest-tertile cutoffs
fit on train, and creates:

| File | What it shows |
|---|---|
| `bucket_score_distribution.csv` | Gold clause counts at each score for train, tune, and validation |
| `bucket_comparison.csv` | Bucket sizes and category coverage under both methods |
| `bucket_examples.csv` | Three representative gold clauses per selected bucket |
| `score_distribution.png` | Train score distribution and both methods' boundaries |

The cutoffs are 1–2 Low, 3 Medium, and 4–5 High. The two methods selected the same boundaries. Tune and
validation are descriptive stability checks only; CUAD has no legal-risk labels, so these results do not
measure legal accuracy. See [`docs/risk_bucket_thresholds.md`](../../docs/risk_bucket_thresholds.md)
for the rationale and examples.
