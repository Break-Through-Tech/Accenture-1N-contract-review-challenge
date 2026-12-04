# Risk validation and threshold sensitivity (issue #37)

How well do the risk rules (#33) and Low/Medium/High cutoffs (#34) agree with the hand-scored validation
set (#36)? Reproduce from the repository root with `python notebooks/rule_validation.py`.

## ⚠️ Read first: what the reference is

The reference is the consensus of the three annotator files in `data/annotations/` (median score, majority
bucket): 76 gold clauses from 49 validation contracts. As `data/annotations/README.md` and
`results/risk_validation/README.md` warn, **where those files came from wasn't verified**, and their scores
closely track an AI-written reference file. Until someone confirms they're independent human judgments,
read "annotators" below as "the #36 annotation files", not "the team". Their pattern fits that warning: they
rank clauses almost identically (Spearman 0.87) but sit at different levels (mean scores 2.33, 2.62 and 3.16),
as shifted versions of one underlying score would. **Treat the reference as unverified and possibly
LLM-assisted.** The agreement between the files may overstate real human agreement. Nobody involved is a
lawyer either, so this measures consistency with the annotation files, not legal correctness.

## Headline: the rules agree weakly with the hand scores, and over-rate

| Comparison (76 clauses, gold spans) | Spearman (scores) | Weighted kappa (1–5 scores) | Cohen's kappa (buckets) | Exact bucket match | Mean score gap |
|---|---|---|---|---|---|
| Annotator vs annotator (mean of 3 pairs): the ceiling | 0.87 | 0.74 | 0.37 | 58% | 0.58 |
| Rules vs each annotator (mean of 3) | 0.23 | | 0.10 | 39% | 1.16 |
| **Rules vs consensus** | **0.27** (95% CI 0.03–0.52) | **0.28** (0.06–0.49) | 0.12 (−0.02–0.27) | 41% | 1.11 |

Intervals are 2,000 bootstrap resamples of **contracts** (the 76 clauses come from 49 contracts, and clauses
from one contract aren't independent). Resampling single clauses gave narrower intervals (Spearman
0.04–0.47). Weighted kappa counts a near miss as partial agreement. Bucket kappa is shown, but it is noisy:
even the annotation files agree on buckets only at 0.37. The rules rank clauses only a little better than
chance.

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

## Why agreement is low (diagnostics; nothing was changed because of them)

- **The category weight sets most scores.** 41 of the 76 clauses end exactly at their category weight,
  because no net signal fired. Category explains a large share of the consensus scores (epsilon-squared 0.37;
  the raw eta-squared of 0.47 is inflated by having 13 small groups).
- **Weight alone vs full rules: can't tell apart.** Scoring by the weight only, with no text signals, gives
  Spearman 0.33 against 0.27 for the full rules. The 95% interval for the difference, resampling contracts,
  is −0.10 to 0.21, so this is within noise. It's a post-hoc diagnostic and didn't inform any change.
- **The weights score how bad a category can be; the annotators scored the clause in front of them.**
  Checked on **train**, not validation: 89% of the 57 train Uncapped Liability gold clauses contain
  exception or carve-out wording ("except for breach of…", "shall not apply to…"). Many are ordinary
  carve-outs from a liability cap. Yet the rules give 56 of the 57 a 5. Renewal Term looks similar: 68 of
  100 train clauses score 4, 65 of them through the "renews automatically" signal, typically an ordinary
  renewal that either party can stop with notice. This explains the largest over-ratings better
  than "the numbers are wrong", and it means a recalibration has to start by defining what is scored, and
  for which party (`docs/rule_recalibration_plan.md`).
- **Within a category,** the signals point roughly the right way, but with about 6 clauses per category
  that can't be told apart from noise.

## Every variant scored on this reference

So the best one isn't cherry-picked, these are all the variants ever scored against these 76 clauses
(`variants_scored_on_validation` in `summary.json`). None was adopted because of its score here:

- the rules as committed (#33/#34), on gold spans;
- the rules on the model's evidence (#32), with fallback sentences scored (before) and left out (after);
- the Medium/High cutoffs moved by −20%, −10%, +10% and +20%, in all combinations (`sensitivity.csv`);
- weight only, no text signals (above);
- the rules before and after the "shall not be deemed a penalty" fix (below).

**Where the penalty fix came from.** The idea came from #36's note on validation clause R14. The fix
changes no train or tune clause; on validation it lowered agreement (Spearman 0.30 → 0.27). It was kept
because the rule's own "not a penalty" signal was plainly meant to cover that wording. It's disclosed
here because it originated from reading a validation disagreement.

## Threshold sensitivity (`sensitivity.csv`)

The Medium (from 3) and High (from 4) cutoffs were each moved by −20%, −10%, +10% and +20%, in all
combinations:

- **Most shifts change nothing.** Rule scores are whole numbers, so moving High from 4 to 3.2 or 3.6, or
  Medium from 3 to 2.4 or 2.7, puts every clause in the same bucket.
- **Raising High to 4.4 or 4.8** (only a 5 is High) moves 23 clauses from High to Medium: kappa 0.12 → 0.16,
  exact match 41% → 46%. That's within noise, and with integer scores and mis-ordered weights, moving
  cutoffs is cosmetic. It isn't a recommendation.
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

These are for the team to decide, not changes. The clauses come from validation contracts, so changing the
rules to fit them would leak. The full plan is in `docs/rule_recalibration_plan.md`:

1. **Define what is scored, and from whose side.** For example, "how urgently a reviewer for [party] should
   read this clause", not "legal risk" (nobody here is a lawyer).
2. **Collect blind scores on tune contracts** with that definition, and re-set the weights there with a
   shrinkage rule written down before anyone looks at the scores.
3. **Re-score about 25 of these 76 clauses with the same blind protocol.** That checks whether this
   reference agrees with blind people, which answers the provenance question directly.
4. **Don't adjust cutoffs or adopt weight-only** on the strength of these numbers; both differences are
   within noise.
5. **Confirm where the #36 annotation files came from** before quoting any of these numbers as human agreement.
