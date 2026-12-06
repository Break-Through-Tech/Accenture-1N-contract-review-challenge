# November review: contract risk triage on CUAD (issue #38)

## What was built

A pipeline that reads a contract and tells a reviewer which contracts to open first, which clauses to look
at, and why. One command runs it end to end (`notebooks/triage_pipeline.py`, #40):

| Stage | What it does | Issue / PR |
|---|---|---|
| Clean + chunk | Same cleaner and 768-token ModernBERT chunker as training | PRs #13, #16 |
| Classify | ModernBERT `ensemble_top2` (mean of two fine-tuned runs) scores each chunk for all 41 CUAD categories, with per-category cutoffs picked on tune | #19, #20, #24, #31 |
| Evidence | Picks the sentences inside each flagged chunk that carry the clause | #32 |
| Clause risk | Rules from the team's risk-factor table score each found clause 1–5 with written reasons; Low/Medium/High buckets | #33, #34, #35 |
| Contract triage | Sums the clause scores into risk points, assigns Review first / Normal / Low, writes the report | #39 |

The 82 validation contracts can run from saved model output on any laptop. New contracts need the model
weights (`docs/triage_pipeline.md`). A Streamlit demo shows the same results interactively (#46, `docs/demo.md`).

All numbers below are on the 82 **validation** contracts. Every choice (model, cutoffs, rules, scoring
method) was made on train or tune contracts, and `test.json` hasn't been touched.

## Results

### 1. Finding clauses (classifier)

| Model (per-category best-F1 cutoffs from tune) | Macro F1 | Micro F1 | Precision | Recall | Macro AP |
|---|---|---|---|---|---|
| TF-IDF + logistic regression baseline | 0.371 | 0.433 | 0.387 | 0.491 | 0.408 |
| **ModernBERT `ensemble_top2`** | **0.559** | **0.664** | 0.633 | 0.698 | **0.593** |

Chunk-level, from `results/error_analysis/experiment_log.csv`. ModernBERT beats the baseline clearly on
every measure. With the best single run (`modernbert_v2_biasinit`), common categories are strong
(validation AP 0.92–0.96 for Governing Law, Insurance, Expiration Date, Parties and Audit Rights), but rare
ones remain weak. Price Restrictions, Non-Disparagement, Source Code Escrow, Most Favored Nation and
Competitive Restriction Exception still score F1 0 at a 0.5 cutoff (`results/README.md`).

### 2. Finding the evidence

#32's sentence picker covers 51% of the gold answer spans, and 33% of its evidence rows overlap a gold
span. For 28% of rows no wording typical of the category was found, so it falls back to the longest
sentence in the chunk (`results/evidence_span_extraction/regex/summary.json`). Generic date and
company-name cues raised coverage from 42% (`results/README.md`).

That fallback is a warning sign. On tune, a category was really in the contract for 96% of the clauses
where wording was found, but only 56% of those with fallback evidence only. Such clauses are now
**unconfirmed**: the fallback sentence is neither scored nor shown. Every clause in the report carries a
**confidence** measured on tune: High (97%), Medium (79–85%) or Low (45%), from whether wording was found
and the model probability (`docs/contract_scoring.md`). On validation, 191 of the 384 clause rows are
High confidence, 103 Medium and 90 Low.

### 3. Scoring risk (rules vs the team validation set)

Compared with the hand scores on 76 gold clauses (#36, #37, `results/rule_validation/README.md`):

| | Spearman (scores) | Weighted kappa (1–5 scores) | Cohen's kappa (buckets) | Exact bucket match |
|---|---|---|---|---|
| Annotator vs annotator (ceiling) | 0.87 | 0.74 | 0.37 | 58% |
| **Rules vs consensus** | **0.27** (95% CI 0.03–0.52) | **0.28** (0.06–0.49) | 0.12 | 41% |

Intervals resample whole contracts, since the 76 clauses come from 49 contracts.

**The rules agree only weakly with the hand scores, and they over-rate.** They call 33 of the 76 clauses
High, while the annotators call 16 High. Most of the gap comes from four categories the annotators rate
well below their table weight: Uncapped Liability, Renewal Term, IP Ownership Assignment and Exclusivity.

**Why:** the category weight sets most scores (41 of 76 clauses end exactly at it), and the weights score
how bad a category *can* be, while the annotators scored the clause in front of them. On **train**, 89% of
Uncapped Liability gold clauses contain exception or carve-out wording, many of them ordinary carve-outs
from a liability cap, yet the v1 rules gave 56 of 57 a 5. A recalibration therefore has to start by defining
what is scored and for which party (`docs/rule_recalibration_plan.md`).

**What doesn't help:**
- Scoring by the weight alone, with no text signals, gives Spearman 0.33. The 95% interval for the
  difference with the full rules is −0.10 to 0.21, so the two can't be told apart.
- Moving the Medium/High cutoffs by ±10–20% changes little.
- On clauses the model finds, scoring from the model's evidence agrees as well as scoring from the gold
  spans, so the weakness is in the rules, not the classifier.

**Caveat:** where the three #36 annotation files came from wasn't verified. Their scores closely track an
AI-written reference file (`data/annotations/README.md`), and they rank clauses almost identically while
sitting at different levels, so treat them as an unverified, possibly LLM-assisted reference. Until that's
confirmed, these numbers show agreement with those files, not proven human judgment.

### 4. End-to-end run on all 82 validation contracts

`python notebooks/triage_pipeline.py --all-val` (results in `results/triage_pipeline/validation/`):

- **All 82 contracts ran cleanly.** They range from about 1,000 to 233,000 characters (1 to 104 chunks)
  and took 0.3–8 s each without a GPU. The largest chunk is 752 model tokens, within the 768 limit.
- **All 82 match #32's saved predictions row for row**, so the pipeline reproduces the evidence stage exactly.
- **Priorities (rules v2, frozen cut-offs):** 7 Review first, 66 Normal, 9 Low (16 / 63 / 3 with the v1
  weights and the original chunk-level cut-offs). 35 contracts get "No limitation of liability found —
  check". The "Renewal found but no notice period" flag is no longer raised from model output (below).
- **Effect of classifier errors on the queue.** Running the same triage on the gold spans of the same
  contracts gives risk points that correlate 0.83 (Spearman) with the model-based ones. 67 of 82
  contracts get the same priority, and the model puts 6 of the 11 gold Review-first contracts in Review
  first, with 1 extra (`gold_vs_model_contracts.csv`). With rules v2 and the original chunk-level cut-offs it
  was 0.82, 66 of 82 and 5 of 11 with 1 extra. With the v1 weights it was 0.77, 70 of 82, and 13 of
  17 with 3 extra. Before unconfirmed clauses stopped being scored from their fallback sentence (v1), it was
  72 of 82 with 1 extra. The choice was made on tune, where the two
  were about even (`docs/contract_scoring.md`), and isn't changed on the strength of validation.

**Failures found and fixed while doing this:**

- **8 of the 82 contracts crashed the contract-scoring step** before a fix. These are contracts where no
  risk-scored clause and no liability cap is found, such as two joint filing agreements, and the same
  happens to any contract with no positive predictions. Their clause table is empty and has no number
  types. Fixed, with tests. All 82 now run.
- An assignment clause reading "(**except** by operation of law)" was scored as *riskier*, as though it
  covered transfers by operation of law. Fixed in the rules. It changed one train and one validation
  gold clause, both staying Low.
- A liquidated-damages clause saying the amount "shall **not** be deemed a penalty" was scored as penalty
  wording. Fixed in the rules. No train or tune clause changed, and one validation clause dropped from
  3 to 1. The annotators rate that clause High for a reason the rules don't check (open-ended costs), so
  the fix lowered rules-vs-consensus Spearman from 0.30 to 0.27 (section 3).
- #34's bucket analysis read raw gold text, unlike everything else, which reads cleaned text. 13 train
  clauses scored differently. It now uses the cleaned text; the cutoffs didn't change.

### 5. Sample output

The top-ranked validation contract's report, with its clause table and evidence, is in
`results/triage_pipeline/validation/sample/`. Three more (one per priority) are in
`results/contract_scoring/sample_reports/`. Each report gives:

- the priority and its reason;
- every flagged clause with its bucket, score, the reasons quoted from the text, the model probability and
  an evidence snippet;
- the liability-cap flags, the missing protections, and the other categories found.

## Limitations

- **Risk validation is against team consensus, not a legal expert,** and the #36 annotations' origin is
  unconfirmed (above). Nobody on the team is a lawyer. The tool is for triage, not legal advice.
- **The risk rules agree weakly with the hand scores and over-rate** four categories (section 3).
  Weights and signals are the team's starting proposal.
- **Single training seed.** Every model was trained once, with seed 0. The confidence intervals cover
  which contracts are in validation, not training randomness.
- **CUAD label noise.** The Phase 7B error analysis (PR #41) found "false positives" that contain explicit
  clause wording, and possibly inconsistent annotations, which point to missing or uneven gold labels.
  These are hypotheses from 30 examples, not measured rates.
- **Weak rare categories** (section 1). The classifier misses about 30% of positive chunks (recall 0.70),
  and 19 of the 76 validation-set clauses (25%) weren't found at all, so "Not found — check" often means
  "the model missed it".
- **Affiliate License-Licensor false positives.** Its tune-picked cutoff is very low (0.01, from 2 tune
  positives). Of the ensemble's 684 validation false positives, 261 are confusions between related
  categories, 63 of them from Affiliate License-Licensor on licensing chunks
  (`results/improvement_experiments/README.md`).
- **Sentence-level evidence.** 28% of evidence rows are fallback sentences. Those clauses are scored at
  their base weight only, and the report points only roughly to where they were flagged (nearest heading and
  position in the contract). A heading-only cap
  sentence makes the rules say "no amount found".
- **Contracts without a liability cap rank low.** They have fewer risky clause types overall. The
  "Not found" flag keeps them out of Low, but doesn't raise them (`docs/contract_scoring.md`).
- **The priority partly measures contract length.** Risk points are summed, so contracts with more clause
  types score higher: on train + tune gold, points correlate 0.58 with length and 0.80 with the number of
  clause types found (rules v2).
- **The "Renewal found but no notice period" flag isn't raised from model output.** It was wrong 14 of 19
  times on tune (and 11 of 13 on validation), because the classifier rarely finds a separate notice-period
  clause. Dropping it was chosen on tune and changed no priority; real cases now go unflagged. The "no
  limitation of liability" flag is wrong for 4 of 35 and misses 2 (`docs/contract_scoring.md`).
- **Live mode hasn't been run here with the real weights**, which aren't in the repo. It was checked
  end to end with stand-in weights, and `predict_check.py` (#31) checked that the weights reproduce the
  saved probabilities.
- **Unseen-contract testing beyond validation** (a crash test on 2–3 `test.json` contracts) wasn't done,
  because it needs the weights. Whoever has them can run
  `python notebooks/triage_pipeline.py --text-file <contract>.txt` on 2–3 test contracts **without
  opening the reports**, before the final frozen evaluation (13B).

## Suggested next steps

1. Confirm where the #36 annotations came from. If needed, collect blind human annotations, ideally on
   tune contracts so validation stays clean.
2. Revisit the four over-rated weights and let text signals carry more of the score, then re-check
   against fresh annotations.
3. Run the crash test above with the real weights.
4. Keep `test.json` untouched until the single frozen final evaluation.
