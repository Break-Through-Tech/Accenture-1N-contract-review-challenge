# Pre-registered experiment: TF-IDF blend and cut-off rules (no GPU)

**Written and committed on 2026-12-05, before any of these configurations was scored.** Background:
`results/contract_level_eval/README.md` and `results/fp_review/README.md`. Half the tune false positives in weak
categories are unrelated boilerplate, concentrated where the cut-off is near zero, and a TF-IDF model beats the
transformer on a few distinctive categories.

## What is compared

**Score.** Per chunk and category, z = (1 − w) · logit(p_transformer) + w · logit(p_tfidf), with
w ∈ {0, 0.1, 0.2, 0.3, 0.5}. p_transformer is `ensemble_top2`. p_tfidf is the existing baseline, rebuilt exactly
as in `notebooks/error_analysis.ipynb`: TF-IDF (20,000 features, 1–2-grams, English stop words) fitted on the
260 training contracts, one logistic regression per category on balanced rows, seed 0. Blending logits makes
the baseline's prior shift (from balanced training) a per-category constant, which changes no ranking. A
contract's score is its highest chunk score; it is flagged when that reaches the category's cut-off.

**Cut-off rules** (all refitted inside each fold, so they are compared fairly):

| Rule | Per category |
|---|---|
| `chunk_best_f1` (current method) | the cut-off with the best chunk-level F1 |
| `contract_best_f1` | the cut-off with the best contract-level F1 |
| `contract_recall_80` | the highest cut-off with contract-level recall ≥ 0.80 |

For `contract_best_f1` and `contract_recall_80`, a category with fewer than 3 positive contracts in the fitting
data gets the median of the other categories' cut-offs instead (shrinking toward a shared value, so 1–2
examples can't set a cut-off near zero).

**No hand-written keyword rules.** The plan considered them, but the tune false positives have already been
read (`results/fp_review/`), so rules written now would be shaped by tune.

## How it is chosen (tune only)

- 5-fold cross-validation over the 66 tune contracts, split by contract (seed 0). Every choice is made on four
  folds and scored on the fifth; held-out scores are pooled.
- **Step 1, w:** chosen by pooled held-out contract-level **macro AP** (categories with a positive tune contract).
- **Step 2, cut-off rule** at that w: chosen by pooled held-out contract-level **macro F1**.
- **Adoption:** a change from the current setup (w = 0, `chunk_best_f1`) is adopted only if the 95% interval of
  the difference, from a paired bootstrap over tune contracts (1,000 resamples), is entirely above zero. Each
  step is decided separately. Otherwise the current setup stays.
- Reported alongside, not used to choose: micro precision and recall of flags, number of flags, and macro F1 on
  the 13 risk categories plus Cap On Liability.

## Then, once

The adopted setup (or the current one) is refitted on all 66 tune contracts and evaluated **once** on the 82
validation contracts at contract level, next to the current setup, with contract-bootstrap intervals. No
change after that. The CUAD test set is not used.

---

# Round 2 (last tuning before the test set): cut-offs for the test metric

**Written and committed on 2026-12-05, before round 2 was scored.** Round 1 adopted contract-level best-F1
cut-offs. The test set's primary metric, fixed afterwards in `docs/test_evaluation_plan.md`, is contract-level
macro **F2** over the 14 risk categories (13 risk-scored + Cap On Liability). This round asks whether cut-offs
chosen for that metric do better. **After this round the pipeline is frozen for the test run.**

## What is compared

- Score: the transformer alone (`ensemble_top2`, w = 0; round 1 rejected the blend).
- **Current:** `contract_best_f1` for all 41 categories (round 1).
- **Candidate:** for the 14 risk categories, the cut-off with the best contract-level **F2**; the other 27
  keep their `contract_best_f1` cut-off. F2 = 5·TP / (5·TP + 4·FN + FP).
- The same fallback as round 1: a category with fewer than 3 positive contracts in the fitting data gets the
  median of the other categories' cut-offs under the same rule.
- One comparison only, so no multiple-comparison correction is needed.

## How it is decided (tune only)

- The same 5-fold cross-validation over the 66 tune contracts (seed 0), cut-offs refitted inside each fold,
  held-out flags pooled.
- **Primary:** held-out contract-level macro F2 over the 14 risk categories.
- **Adoption:** only if the 95% paired-bootstrap interval of candidate minus current (over tune contracts,
  1,000 resamples) is entirely above zero. Otherwise the current cut-offs stay.
- Reported, not used to decide: risk-category recall and precision, flags per contract over the 14 categories,
  and macro F1 over all categories.

## Then

The decided cut-offs are refitted on all of tune and scored **once** on validation next to the current ones.
No change after that. Nothing else in the pipeline is tuned before the test run.
