# Risk validation and threshold sensitivity (issue #37)

How well do the risk rules (#33) and Low/Medium/High cutoffs (#34) agree with the hand-scored validation
set (#36)? Reproduce from the repository root with `python notebooks/rule_validation.py`.

## ⚠️ Read first: what the reference is

The reference is the consensus of the three annotator files in `data/annotations/` (median score, majority
bucket): 76 gold clauses from 49 validation contracts. As `data/annotations/README.md` and
`results/risk_validation/README.md` warn, **where those files came from wasn't verified**, and their scores
closely track an AI-written reference file. Until someone confirms they're independent human judgments,
read "annotators" below as "the #36 annotation files", not "the team". The agreement between them
(Spearman 0.87) may overstate real human agreement. Nobody involved is a lawyer either, so this measures
consistency with the annotation files, not legal correctness.

## Headline: the rules agree weakly with the hand scores, and over-rate

| Comparison (76 clauses, gold spans) | Spearman (scores) | Cohen's kappa (buckets) | Exact bucket match | Mean score gap |
|---|---|---|---|---|
| Annotator vs annotator (mean of 3 pairs): the ceiling | 0.87 | 0.37 | 58% | 0.58 |
| Rules vs each annotator (mean of 3) | 0.23 | 0.10 | 39% | 1.16 |
| **Rules vs consensus** | **0.27** (95% CI 0.04–0.47) | **0.12** (95% CI −0.03–0.27) | **41%** | 1.11 |

Intervals are 2,000 bootstrap resamples of the clauses. The rules rank clauses only a little better than
chance, and their bucket agreement is far below the annotators' agreement with each other.

These numbers include the fix for "shall **not** be deemed a penalty", which the rules used to read as penalty
wording. It changed one clause, R14 (Liquidated Damages), from 3 to 1. The annotators rate R14 High because
the construction costs it reimburses are open-ended, which no rule checks, so the fix lowered agreement
(Spearman was 0.30). The fix was made because the old reading was wrong, not to match these scores.

**The main error is over-rating.** The rules call 33 clauses High, while the consensus calls 16 High:

| Rule bucket ↓ / consensus → | Low | Medium | High |
|---|---|---|---|
| Low | 17 | 9 | 1 |
| Medium | 3 | 6 | 7 |
| **High** | **16** | 9 | 8 |

The rules call only one consensus-High clause Low (R14, above), but 16 of their 33 High clauses are Low to the
annotators.

**By category** (`category_bias.csv`, 6 clauses each except MFN with 4), mean rule score minus mean consensus score:

| Rules rate higher than the annotators | Gap | Rules rate lower | Gap |
|---|---|---|---|
| Uncapped Liability (weight 5) | +2.2 | Audit Rights (2) | −0.8 |
| Renewal Term (3) | +1.8 | Anti-Assignment (2) | −0.7 |
| IP Ownership Assignment (4) | +1.7 | Change Of Control (4) | −0.5 |
| Exclusivity (4) | +1.5 | Most Favored Nation (3) | −0.5 |
| Non-Compete (4) | +1.0 | Liquidated Damages (3) | −0.7 |

The rules start every clause from its category weight and move at most ±2, so a category the annotators
rate lower than its weight is over-rated almost every time. For example, the rules give every Uncapped
Liability clause a 5.

## Threshold sensitivity (`sensitivity.csv`)

The Medium (from 3) and High (from 4) cutoffs were each moved by −20%, −10%, +10% and +20%, in all
combinations:

- **Most shifts change nothing.** Rule scores are whole numbers, so moving High from 4 to 3.2 or 3.6, or
  Medium from 3 to 2.4 or 2.7, puts every clause in the same bucket.
- **Raising High to 4.4 or 4.8** (only a 5 is High) moves 23 clauses from High to Medium and improves
  agreement a little: kappa 0.12 → 0.16, exact match 41% → 46%. That's consistent with the over-rating
  above, but it's small and within the interval.
- **Raising Medium to 3.3 or 3.6** (score 3 becomes Low) makes agreement worse: kappa 0.12 → 0.01–0.05.

So the conclusions don't hinge on where the #34 cutoffs sit. The bigger problem is the clause scores
themselves.

## Gold spans vs model predictions (`gold_vs_model.csv`)

The same 76 clauses were scored from the model's own evidence (#32 saved predictions), to separate rule
errors from classifier errors. Model evidence is scored the way the pipeline scores it: #32's fallback
sentences are left out, and a clause with nothing else is "unconfirmed" and gets its base weight
(`docs/contract_scoring.md`).

- The model **missed 19 of the 76 clauses** (25%), most often Liquidated Damages (4), Termination for
  Convenience, Non-Compete and Exclusivity (3 each). A missed clause gets no score at all. That's a bit worse
  than the "misses roughly 1 in 5" in the risk-factor table.
- Of the 57 clauses it found, **21 are unconfirmed**: no wording typical of the clause was found in the
  flagged passage.
- On the 57, rules run on the model's evidence agree with the consensus **as well as rules run on the gold
  spans**: Spearman 0.36 vs 0.36, kappa 0.26 vs 0.20. 79% of those clauses get the same score either way.
- Scoring the fallback sentences as well, as before, agrees slightly less (Spearman 0.35, kappa 0.23), so
  leaving them out doesn't cost agreement. That's a check, not a reason for the change; the change was
  decided on tune.

So for clauses the model finds, the weak agreement comes from the **rules**, not the classifier. The
classifier's cost is the clauses it misses.

## What this suggests (not applied)

These are suggestions for the team, not changes. The clauses come from validation contracts, so changing
the rules to fit them would leak. With 6 clauses per category and unverified annotations, each one is a
hypothesis to test, not a finding.

1. **Revisit the weights where the gap is largest:** Uncapped Liability, Renewal Term, IP Ownership
   Assignment and Exclusivity look too high, and Audit Rights, Anti-Assignment and Change of Control
   slightly low. The risk-factor table already says weights should move if annotators consistently rank a
   category differently.
2. **Let text signals matter more than the category.** Today the weight sets most of the score, and a
   clause can move at most ±2 from it.
3. **Consider High = 5 only** if the weights stay as they are. It's the one cutoff shift that helped.
4. **Test any change on fresh clauses.** For example, annotate a small sample from the tune contracts
   (blind, by people who haven't seen the rules) and keep the validation set untouched for the final numbers.
5. **Confirm where the #36 annotation files came from** before quoting any of these numbers as human agreement.
