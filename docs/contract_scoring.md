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
| **Review first** | 8 or more risk points (about four High clauses' worth) | 27 (8%) |
| **Normal** | Everything else | 262 (80%) |
| **Low** | At most 1 risk point, no High clause, and no missing protection | 37 (11%) |

Counts use rules v2 (`docs/risk_factors.md`). With the v1 weights they were 69 / 236 / 21.

- **Missing protections keep a contract out of Low.** This is how the issue's "include risks from missing
  clauses" is handled without breaking the table's rule that missing clauses add no risk score. A contract
  missing a liability cap, or a renewal clause without a notice period, gets no extra points but still
  needs a reviewer to check it, so it's never Low. Without this rule, 115 contracts (35%) would be Low instead of 37.
- The 8-point line was set on train + tune gold with the v1 weights, where it put about a fifth of contracts
  in Review first. With rules v2 it puts 8% there. It was **not** moved to bring back a fifth: that would
  tune a cut-off to a target share rather than to evidence. It's a constant (`REVIEW_FIRST_MIN_POINTS`), so
  the team can move it if a different queue size is wanted.
- Contracts are ranked by priority, then risk points. Ties go to more High clauses, then a higher top
  score, then contract id, so the ranking is the same every run.

## The report

`render_report` writes one Markdown report per contract:

1. **Priority and risk points**, with the reason for the priority.
2. **Flagged clauses**, highest score first. For each: category, bucket, score, **confidence**, every
   reason behind the score (with the matched words quoted), and an evidence snippet. Unconfirmed clauses
   (only #32's fallback sentence, see below) show no evidence.
3. **Liability cap**: the Cap On Liability flags (amount found, no amount, many exclusions), with evidence.
4. **Missing protections**: the "Not found — check" flags.
5. **Also found (not risk-scored)**: the other categories the model found.

Three sample reports for validation contracts, made from the saved model predictions (#32), are in
`results/contract_scoring/sample_reports/`: the top Review first contract, the middle Normal one and the
first Low one.

Reproduce from the repository root (about 2 minutes, most of it reading the CUAD JSON):

    python notebooks/contract_scoring.py

## Confidence and unconfirmed clauses

Code: `notebooks/clause_confidence.py`; numbers: `results/clause_confidence/`. Everything here was
measured and chosen on the 66 tune contracts.

When #32 finds no wording typical of a flagged category in the chunk, it falls back to the chunk's longest
sentence. On tune that sentence overlapped the real clause only 13% of the time, and these flags are often
wrong: the category was really in the contract for 56% of them, against 96% when wording was found. The
rules used to score that sentence anyway, so unrelated text could move a clause's score.

A clause with only fallback evidence is now **unconfirmed**. Its fallback sentence is neither scored nor
shown, so its score is the category's base weight. The report says where to look instead, e.g. "None found:
read the flagged passage, near “12.5 ASSIGNMENT”, about 63% through the contract". The heading is the last
heading-like text within about one chunk (4,000 characters) before the flagged passage. It's a pointer, not a
parse: on a sample of 40 train clauses it found a heading for 28, and a few of those were an earlier section
or a capitalised word that isn't a heading. On validation, 72% of unconfirmed clauses get a heading; the
others get the position only.

**Confidence** is the share of tune clauses in the same group that were really in the contract (CUAD gold).
The groups were fixed before measuring: wording found or not, and model probability at least 0.5 or not
(the rules' existing low-confidence line). Labels are High ≥ 90%, Medium ≥ 60%, otherwise Low.

| Wording found | Model probability | Tune clauses | Really in contract | Label |
|---|---|---|---|---|
| yes | ≥ 0.5 | 560 | 97% | High |
| yes | < 0.5 | 73 | 79% | Medium |
| no | ≥ 0.5 | 113 | 85% | Medium |
| no | < 0.5 | 301 | 45% | Low |

Measured with the frozen cut-offs (`results/classifier_experiment/round2/`); with the original chunk-level
cut-offs the last two rows were 81% of 42 and 42% of 218.

Confidence says whether the clause is *there*. It doesn't say whether the rules scored it right; that is
#37's question, and the answer there is "only weakly".

**How much unconfirmed clauses count** (`UNCONFIRMED_POLICY`). Each option was compared with the queue built
from the gold spans of the same tune contracts (`policy_comparison_tune.csv`):

| Unconfirmed clauses | Spearman (points vs gold) | Same priority (of 66) | Gold Review first found (of 14) | Extra Review first |
|---|---|---|---|---|
| Score the fallback sentence (before) | 0.860 | 52 | 11 | 8 |
| **Count at base weight (chosen)** | 0.863 | 51 | 11 | 9 |
| Don't count | 0.803 | 42 | 1 | 2 |
| Count × confidence | 0.870 | 53 | 6 | 2 |

Dropping unconfirmed clauses loses almost every Review-first contract, because many real risky clauses are
only found this way. Weighting by confidence ranks slightly better but finds 6 of 14 Review-first contracts
instead of 11. For a triage queue, missing a risky contract costs more than an extra review, so unconfirmed
clauses count in full at their base weight. That ranks about the same as before, without reading unrelated
text. The confidence is shown next to every score, so the reviewer can see which High clauses are uncertain.

## Checks without risk labels

`python notebooks/contract_level_checks.py` (about 1 minute) writes `label_free_checks.json` and
`weight_sensitivity_train_tune_gold.csv`. Nothing was changed because of these results.

- **The priority partly measures how long and broad a contract is.** On train + tune gold, risk points
  correlate 0.58 with contract length and 0.80 with the number of clause types found (0.59 and 0.84 with
  the v1 weights). The median Review-first contract has 119,252 characters, against 29,635 for Normal. That follows from summing points:
  more clause types, more points.
- **No single weight drives the queue.** Moving any one category weight by ±1 changes the priority of at
  most 17 of the 326 train + tune contracts (5%); Anti-Assignment, Renewal Term and Exclusivity matter most.
  Moving Uncapped Liability (now 3) by ±1 changes 5–11. These describe the rules; no weight was changed
  because of them.
- **The "renewal but no notice period" flag was mostly wrong, so it's no longer raised from model
  output.** The classifier rarely finds a separate notice-period clause, often because the notice sits
  inside the renewal sentence. On tune, the flag was wrong 14 of 19 times and missed 5 of 10 real cases.
  - Five options were fixed in advance and compared on tune with the flag from gold spans: keep it; only for
    confirmed renewals; not when the renewal wording mentions notice; both; drop it.
  - The rule was fewest false plus missed flags. Dropping it won (10 errors, against 13–19 for the others)
    and changed no tune priority.
  - On validation (reported once afterwards) it removes 11 false flags; the 6 real cases go unflagged,
    where 2 were caught before.
  - Gold-span scoring still raises the flag, as the risk-factor table says.

  The "no limitation of liability" flag stays: on validation 4 of 35 are false and 2 are missed (5 of 38
  false and none missed with the original chunk-level cut-offs).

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
