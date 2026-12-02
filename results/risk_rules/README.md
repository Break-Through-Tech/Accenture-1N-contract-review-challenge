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
