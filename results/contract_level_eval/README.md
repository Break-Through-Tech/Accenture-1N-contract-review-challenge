# Contract-level evaluation of the clause classifier

`python notebooks/contract_level_eval.py` (saved probabilities, no GPU; about 20 minutes for the bootstrap).
Model: `ensemble_top2` with the per-category cut-offs chosen on tune. **Reporting only: nothing was chosen from
these numbers.** Validation has been used for reporting before, so the CUAD test set remains the only clean
number.

**Why:** triage asks "does this contract contain clause X?". Chunk-level scores count a clause once per
750-token chunk it touches (1.7 positive chunks per positive contract on train) and are very noisy for rare
categories. Here a contract has the clause if any chunk is positive, its score is its highest chunk
probability, and it is flagged if any chunk reaches the cut-off, as in the pipeline.

## Summary (95% intervals resample contracts)

Flags use the frozen cut-offs (contract-level F1, with F2 for the 13 risk-scored categories;
`results/classifier_experiment/`). AP doesn't depend on cut-offs. Values with the original chunk-level
cut-offs are in brackets.

| | Tune (66) | Validation (82) | Validation without the train duplicate (81) |
|---|---|---|---|
| Macro AP | 0.77 (0.74–0.83) | 0.77 (0.75–0.82) | 0.77 (0.75–0.83) |
| Macro AP lift over base rate | 0.44 (0.41–0.51) | 0.44 (0.41–0.50) | 0.44 (0.41–0.50) |
| Macro recall of flags | 0.83 [0.76] | 0.79 [0.78] | 0.79 |
| Micro precision / recall of flags | 0.80 / 0.94 [0.82 / 0.86] | 0.75 / 0.89 [0.79 / 0.84] | 0.75 / 0.89 |
| 13 risk categories + Cap: macro AP | 0.84 (0.79–0.91) | 0.79 (0.76–0.85) | 0.80 (0.75–0.86) |
| 13 risk categories + Cap: macro recall | 0.90 [0.80] | 0.81 (0.74–0.86) [0.76] | 0.81 |

For comparison, chunk-level validation macro AP is 0.59. Per category: `per_category_tune.csv`,
`per_category_val.csv`. Macro averages cover categories with at least one positive contract (40 on validation:
Unlimited/All-You-Can-Eat-License has none).

## Findings

- **At contract level the classifier is much stronger** (macro AP 0.77 vs 0.59 per chunk), and tune and
  validation agree. Much of the chunk-level weakness is about *which chunk*, not *whether the contract has it*.
- **Some chunk-level failures were artefacts.** Source Code Escrow scored 0.10 AP per chunk on validation, but
  its 2 positive chunks are from 1 contract, which the model ranks first (AP 1.00). With one positive contract
  that number is not informative either.
- **The weak categories are still weak**, now measured more fairly: Price Restrictions (AP 0.10, 2 positive
  contracts), Affiliate License-Licensor (0.34), Affiliate License-Licensee (0.41), Most Favored Nation (0.42),
  Non-Disparagement (0.45), Liquidated Damages (0.47, recall 0.30), Post-Termination Services (0.54).
- **Near-zero cut-offs over-flag:** Affiliate License-Licensor flags 38 of 82 contracts (precision 0.11),
  Price Restrictions 21 (0.10), Most Favored Nation 19 (0.16), Volume Restriction 36 (0.28).
- **Risk categories that miss real clauses:** Liquidated Damages (recall 0.30), Change Of Control (0.54),
  Non-Compete (0.56), Termination For Convenience (0.62). Uncapped Liability over-flags (precision 0.50).

## Duplicate contracts across splits (`cross_split_duplicates.csv`)

CUAD files some agreements twice. Two cross the split (TF-IDF cosine ≥ 0.9 to a training contract):

| Split | Contract | Training match | Cosine |
|---|---|---|---|
| Validation | ADUROBIOTECH … CONSULTING AGREEMENT | the same file with "(1)" | 1.00 (identical text) |
| Tune | ARMSTRONGFLOORING … INTELLECTUAL PROPERTY AGREEMENT | ArmstrongFlooringInc … Intellectual Property Agreement | 0.94 |

Removing the validation duplicate changes nothing beyond the third decimal. The splits are left as they are, so
earlier results stay comparable; the test set wasn't checked, to keep it untouched.
