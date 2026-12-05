# Plan: recalibrating the risk rules without overfitting

**Status: proposal for the team; the tooling is ready.** No weights have been changed. The rules stay as they
are (call them **rules v1**) until the team agrees to this plan. Background: `results/rule_validation/README.md`
(#37) and the outside-AI reference in `results/rule_validation/llm_reference/`.

**Ready to use:** the blind guide (`docs/risk_annotation_guide_v2.md`), the blank tune and overlap sheets
(`data/annotations_v2/`) and the script for sections 2–4 (`notebooks/rule_recalibration.py`: `sample`,
`agreement`, `apply`). `apply` only writes a proposal (`results/rule_recalibration/proposed_rules_v2.json`); it
doesn't edit `risk_rules.py`.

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

*Team decision:* keep "the contract as a whole", or name a party (e.g. "we are the customer")? Naming a
party is more natural for annotators, but it breaks comparability with the 76 old scores and doesn't match
CUAD, which doesn't say whose side we're on.

## 2. Blind annotation protocol (v2)

Changes from `docs/risk_annotation_guide.md`:

- **Don't show the "riskier when / less risky when" table.** It's the rules' signals, so showing it makes
  agreement with the rules circular. Keep only the 1–5 anchors.
- **Anchors from train.** Add 3 worked examples per score level, taken from **train** clauses.
- **Score only.** The bucket is derived from the score (1–2 Low, 3 Medium, 4–5 High), so the two can't drift.
- **Add a "favours" field:** us / them / mutual / neutral / can't tell, plus a one-line reason. It gives
  labels for a future mutuality signal without inventing one from validation clauses.
- **Category label:** pilot both ways on 10 **train** clauses. CUAD spans are often fragments that are
  hard to read without the label, so hiding it may not work. Record the choice.
- **Order:** random, not grouped by category.
- **Self-consistency:** about 8 clauses appear twice, far apart, to measure each annotator's consistency.
- **Independence:**
  - no LLMs while annotating;
  - no discussion until everyone has handed in;
  - annotators ideally didn't write the rules or `docs/risk_factors.md`.
- **Agreement first:** inter-annotator agreement is computed and reported *before* anyone compares with
  the rules.

## 3. What to annotate

| Set | Clauses | Purpose | Who sees rule outputs |
|---|---|---|---|
| **Tune** | 72 (+8 repeats): ~6 per category (Most Favored Nation 2, Liquidated Damages 4: all there are on tune). Within each category, about half where a rule signal fired and half where none did. At most 2 per contract. The same clauses the outside AI scored | Re-set the weights (section 4) | Analysts only, after annotation |
| **Validation overlap** | 26 of the 76 #36 clauses (2 per category), renumbered, re-scored blind | Do the old files agree with blind people? (answers the provenance question) | Nobody until the end |
| **Test** *(team decision)* | ~80, same design | The only clean evaluation of rules v2 | Nobody until rules v2 are frozen |

At least 3 annotators, each scoring every clause. At about 1 minute per clause, the tune and overlap sets
take about 2 hours each.

**Test annotations need an explicit team decision.** They mean people reading `test.json` contracts, which
so far nobody has. Reading text and writing labels isn't leakage; looking at model or rule results on test
before the final run would be. Without them, rules v2 can only be evaluated on validation, which has
already been used for diagnostics.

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
  intervals, reported next to the annotators' own agreement. Bucket kappa is secondary.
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
- **Don't let anyone annotate with an LLM** without labelling the file as LLM output.

## Launch checklist (before the sheets go out)

- [ ] Section 4 signed off and dated (it is already written with k = 4).
- [x] Worked examples in `docs/risk_annotation_guide_v2.md`: 15 **train** clauses, 3 per score level,
      chosen and scored by an AI model (`data/annotations_v2/worked_examples.csv`).
- [ ] Category label shown or hidden decided (the sheets show it; hide it by deleting the column if the pilot
      says so).
- [ ] At least 3 annotators named, ideally including someone with legal or procurement background.

## Decisions needed from the team

- [ ] Who confirms where the #36 annotation files came from?
- [ ] Construct: "contract as a whole" (recommended, comparable) or a named party?
- [ ] Annotators: who, and are they independent of the rules?
- [ ] Category label shown or hidden (after the train pilot)?
- [ ] Collect test annotations?
- [ ] Sign off section 4, with a date, before the tune scores are opened.
