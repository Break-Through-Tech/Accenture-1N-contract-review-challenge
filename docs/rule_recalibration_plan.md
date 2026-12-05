# Plan: recalibrating the risk rules without overfitting

**Status: done (2026-12-05).** Rules v2 are in `notebooks/risk_rules.py` (`WEIGHTS_V1` keeps the original
weights). Results and the one validation evaluation: `results/rule_recalibration/README.md`. In short, v2
corrects the over-scoring (Uncapped Liability 5→3 and four other weights down) but doesn't improve the ranking,
which depends on the text signals.

**The annotators are AI models, not people.** Several different models score the same clauses blind
(`docs/risk_annotation_guide_v2.md`), and their consensus is the reference. This trades legal judgment for
speed and consistency: the rules get tuned to how AI models read clauses, and models can share blind spots.
Every result is labelled as AI-based.

**Ready to use:** the run protocol (`docs/risk_annotation_guide_v2.md`), the prompts and clause sheets
(`data/annotations_v2/`), and the script (`notebooks/rule_recalibration.py`: `sample`, `prompt`,
`agreement`, `apply`).

## Why

The rules agree only weakly with the #36 reference (Spearman 0.27, 95% CI 0.03–0.52, resampling contracts).
An outside AI model, scoring 72 **tune** clauses blind, gives almost the same picture: Spearman 0.29
(0.08–0.50), with signals adding nothing measurable over the category weight, while the AI was fully
self-consistent on repeats. Two independent references agreeing on ~0.3 points at the rules, not the
references. Two causes stand out, and neither can be fixed by tuning on the 76 validation clauses:

1. **The weights answer a different question from the one the annotators were asked.** The #36 guide asks
   "how much does this clause need a reviewer's attention, for the contract as a whole". The weights in
   `docs/risk_factors.md` describe how bad a *category* can be. On train, 89% of Uncapped Liability
   clauses are exceptions or carve-outs (often ordinary ones), yet the rules give 56 of 57 a 5.
2. **The reference is weak.** Where the #36 files came from is unverified. They rank clauses almost
   identically but at different levels. And the #36 guide showed annotators the rules' own "riskier when /
   less risky when" table, so they weren't blind to the rules' logic.

## 1. What is scored

Keep the #36 definition, so new scores are comparable with the old reference: **"How much does this
clause need a reviewer's attention, for the contract as a whole? A clause that is one-sided in either
direction needs more than a mutual one."** Don't call it legal risk anywhere; nobody on the team is a lawyer.

**Decided:** keep "the contract as a whole". Naming a party would break comparability with the 76 old scores,
and CUAD doesn't say whose side we're on.

## 2. Blind annotation protocol (v2)

Changes from `docs/risk_annotation_guide.md`:

- **Don't show the "riskier when / less risky when" table.** It's the rules' signals, so showing it makes
  agreement with the rules circular. Keep only the 1–5 anchors.
- **Anchors from train.** Add 3 worked examples per score level, taken from **train** clauses.
- **Score only.** The bucket is derived from the score (1–2 Low, 3 Medium, 4–5 High), so the two can't drift.
- **Add a "favours" field:** us / them / mutual / neutral / can't tell, plus a one-line reason. It gives
  labels for a future mutuality signal without inventing one from validation clauses.
- **Category label: shown.** CUAD spans are often fragments that are hard to read without it. The prompt
  says to use it to understand the text, not as the score.
- **Order:** random, not grouped by category.
- **Self-consistency:** about 8 clauses appear twice, far apart, to measure each annotator's consistency.
- **Independence:**
  - at least 3 different models, ideally from different companies;
  - each in a fresh chat, without memory or custom instructions, seeing only the prompt;
  - not the model that chose the worked examples;
  - answers saved exactly as returned, with the model and version recorded.
- **Agreement first:** inter-annotator agreement is computed and reported *before* anyone compares with
  the rules.

## 3. What to annotate

| Set | Clauses | Purpose | Who sees rule outputs |
|---|---|---|---|
| **Tune** | 72 (+8 repeats): ~6 per category (Most Favored Nation 2, Liquidated Damages 4: all there are on tune). Within each category, about half where a rule signal fired and half where none did. At most 2 per contract. The same clauses the outside AI scored | Re-set the weights (section 4) | Analysts only, after annotation |
| **Validation overlap** | 26 of the 76 #36 clauses (2 per category), renumbered, re-scored blind | Do the old files agree with blind models? (bears on the provenance question) | Nobody until the end |

At least 3 models, each scoring every clause.

**Test annotations: not collected.** They would mean reading `test.json`, which stays untouched. Rules v2 is
evaluated once on validation (section 5).

## 4. Pre-registered rules

Fill these in, date them and commit them **before** the tune scores are opened. Then apply them as written.

- **Weights.** New weight per category = round((n × tune mean + k × old weight) / (n + k)), with
  **k = 4**. With ~6 clauses per category, a raw mean has a standard error of about 0.4–0.5 on the 1–5
  scale, so the old weight acts as a prior. k is arbitrary; what matters is that it's fixed first.
- **Signals.** On tune, compare rules v2 with and without text signals (Spearman against the tune
  consensus, 95% contract-bootstrap interval of the difference). Drop the signals only if that interval is
  entirely in favour of weight-only. Otherwise keep them, since they are interpretable and expected to tie
  at this sample size.
- **Cutoffs.** Unchanged (Low 1–2, Medium 3, High 4–5). Moving them didn't matter (#37).
- **Metrics.** Spearman and quadratic-weighted kappa on 1–5 scores, both with 95% contract-bootstrap
  intervals, reported next to the models' agreement with each other. Bucket kappa is secondary.
- **Negation fixes.** Only for bugs shown on **train** examples, logged with the example.

## 5. Freeze and evaluate once

1. Apply section 4 on tune and freeze **rules v2**.
2. Run once on validation:
   - v1 and v2 against the old #36 reference and against the ~25 blind overlap clauses;
   - the contract-level checks (`results/contract_scoring/label_free_checks.json`).
3. No changes after that.
4. Final run on test: classifier metrics, and rules v2 against the test annotations if the team chose to
   collect them.

## What not to do

- **Don't set weights from the 76 validation clauses' means.** It breaks the protocol, leaves no clean
  check before test, and fits an unverified reference.
- **Don't adopt weight-only or High = 5 only** because of validation numbers; both are within noise.
- **Don't fix rules by reading the #36 disagreement list and re-scoring the same 76 clauses.** Any fix is
  tuned to clauses picked *because* they disagree. Regression to the mean then makes it look better
  than it is.
- **Don't judge a fix on the categories it was aimed at;** judge on tune or test.
- **Don't hand-edit a model's answer.** If it's malformed, ask the model to re-send it.
- **Don't add or drop a model after seeing how it agrees with the rules.** The model list is fixed when the
  first `agreement` run is done.

## Checklist

- [x] Construct: "the contract as a whole".
- [x] Category label shown.
- [x] Worked examples: 15 **train** clauses, 3 per score level, chosen and scored by an AI model
      (`data/annotations_v2/worked_examples.csv`).
- [x] Section 4 fixed (k = 4) before any v2 score was seen.
- [x] No test annotations.
- [x] Three models (A, B, C) on tune and overlap, in `data/annotations_v2/models.csv`. Names and versions
      weren't recorded.
- [ ] Record which model scored `results/rule_validation/llm_reference/` and which chose the worked examples
      (still unknown).
- [x] `agreement` on both sets, then `apply` on tune, then rules v2 written into `risk_rules.py`.
- [x] One evaluation on validation (section 5).
- [x] Outputs regenerated with v2 (see `results/rule_recalibration/README.md`); nothing else re-tuned.
