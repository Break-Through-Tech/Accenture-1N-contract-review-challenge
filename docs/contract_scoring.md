# Contract scoring and triage report (issue #39)

The rules (#33) score each clause from 1 to 5, and #34 maps those scores to Low/Medium/High. This step
turns a contract's clause scores into **one score and one review priority per contract**, and produces the
report a reviewer reads. Code: `notebooks/contract_scoring.py`. Outputs: `results/contract_scoring/`.

## Contract score: risk points

Each risk-scored clause type that's found adds the points its score sits **above Low**:

| Clause score | Bucket (#34) | Points |
|---|---|---|
| 1–2 | Low | 0 |
| 3 | Medium | 1 |
| 4 | High | 2 |
| 5 | High | 3 |

The contract score is the sum. Cap On Liability adds nothing because it's flag-only, and missing clauses add
nothing because the risk-factor table only flags them.

### Why this method

Three aggregations from the issue were compared on the **gold** spans of the 326 train + tune contracts.
Validation contracts weren't used to choose. CUAD has no contract-level risk labels, so the comparison
checks how well each method *ranks*, not whether its rankings are right:

| Method | Distinct values | Chance two contracts tie | Ranking kept after 1 missed clause per contract | after 20% of clauses missed at random | Correlation with number of clause types |
|---|---|---|---|---|---|
| **Risk points (chosen)** | 17 | **0.10** | **0.95** | **0.93** | 0.90 |
| Highest clause score | 6 | 0.29 | 0.87 | 0.90 | 0.72 |
| Number of High clauses | 7 | 0.22 | 0.92 | 0.92 | 0.83 |

"Ranking kept" is the Spearman correlation between the full ranking and the ranking after dropping clauses,
which simulates the classifier missing them (it misses about 1 in 5 real clauses). It's averaged over 30
random draws.

- **Highest clause score** can't separate contracts. 38% of them top out at 5 and another 36% at 4, so
  almost everything ties near the top, and one missed clause can drop a contract a whole level.
- **Number of High clauses** ignores Medium clauses and treats a 4 the same as a 5.
- **Risk points** separates contracts best and moves least when a clause is missed. Its cost is that it
  partly counts clause types (correlation 0.90): a contract with many risky clause types scores higher. For
  triage that's mostly intended, because more risky clauses means more to review. It also means long
  contracts tend to rank higher.

The comparison is in `results/contract_scoring/method_comparison.csv`.

## Priority levels

| Priority | Rule | Train + tune gold contracts |
|---|---|---|
| **Review first** | 8 or more risk points (about four High clauses' worth) | 69 (21%) |
| **Normal** | Everything else | 236 (72%) |
| **Low** | At most 1 risk point, no High clause, and no missing protection | 21 (6%) |

- **Missing protections keep a contract out of Low.** This is how the issue's "include risks from missing
  clauses" is handled without breaking the table's rule that missing clauses add no risk score. A contract
  missing a liability cap, or a renewal clause without a notice period, gets no extra points but still
  needs a reviewer to check it, so it's never Low. Without this rule, 82 contracts (25%) would be Low instead of 21.
- The 8-point line was set on train + tune gold, where it puts about a fifth of contracts in Review first.
  It's a constant (`REVIEW_FIRST_MIN_POINTS`) so #37 and the team can move it.
- Contracts are ranked by priority, then risk points. Ties go to more High clauses, then a higher top
  score, then contract id, so the ranking is the same every run.

## The report

`render_report` writes one Markdown report per contract:

1. **Priority and risk points**, with the reason for the priority.
2. **Flagged clauses**, highest score first. For each: category, bucket, score, every reason behind the
   score (with the matched words quoted), the model probability, and an evidence snippet. If the evidence
   is only #32's fallback sentence (no wording typical of the clause was found), the row says so, so
   nobody mistakes it for the clause.
3. **Liability cap**: the Cap On Liability flags (amount found, no amount, many exclusions), with evidence.
4. **Missing protections**: the "Not found — check" flags.
5. **Also found (not risk-scored)**: the other categories the model found.

Three sample reports for validation contracts, made from the saved model predictions (#32), are in
`results/contract_scoring/sample_reports/`: the top Review first contract, the middle Normal one and the
first Low one.

Reproduce from the repository root (about 2 minutes, most of it reading the CUAD JSON):

    python notebooks/contract_scoring.py

## Known limits

- **Contracts without a liability cap score low.** On train + tune gold, the 144 contracts with no cap
  label average 2.5 risk points, against 5.9 for the 182 with one, and only 9 of them are Review first.
  They have fewer risky clause types overall. In CUAD, every contract labelled Uncapped Liability also has
  a cap label. The "No limitation of liability found — check" flag keeps them out of Low, but if the team
  thinks a missing cap matters more, the risk-factor table would need to score absence, which it
  deliberately doesn't today.
- **The evidence is sentence-level (#32).** The model flags 768-token chunks and #32 picks sentences
  inside them. When the picked sentence is only a heading (e.g. "LIMITATION OF LIABILITY"), the rules
  can't see the amount and say "no amount or formula found — check", which is the right advice but a
  false alarm when the amount is in the next sentence.
- **No legal ground truth.** These checks show the score is stable and separates contracts. They don't
  show it's right. #37 compares the clause scores with the team's hand scores.
