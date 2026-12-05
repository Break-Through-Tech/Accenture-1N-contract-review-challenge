# False-positive review: weak categories, tune only

`python notebooks/fp_review.py` builds the sheet. Fixed before any passage was read: the categories with tune
contract-level AP below 0.80 (`results/contract_level_eval/per_category_tune.csv`), up to 6 false-positive
contracts each (flagged at the tune cut-off, no gold span), highest probability first. Each passage is the
cue-matched sentences of the contract's highest-probability chunk. 57 passages from 12 categories.

| File | What it is |
|---|---|
| `fp_sheet.csv` | id, flagged category, passage (what the reader sees) |
| `fp_key.csv` | contract, chunk, probability, cut-off, and the other CUAD labels in that chunk |
| `definitions.csv`, `prompt.md` | CUAD's definitions of the 41 categories, and the tagging prompt |
| `ai_tags_run1.csv` | **An AI model's tags, not a person's** (model not recorded), saved as returned |

## Results (one AI reader; treat as indicative)

| Verdict | Passages |
|---|---|
| Unrelated text | 27 (47%) |
| A related clause type | 24 (42%) |
| Really the clause (CUAD label missing) | 5 (9%) |
| Unclear | 1 |

- **Half the false positives are unrelated boilerplate** (indemnities, entire-agreement, confidentiality,
  notices). They concentrate in categories with near-zero cut-offs: Price Restrictions 5 of 6, No-Solicit Of
  Customers 4 of 4, Non-Disparagement 4 of 5. There the model hasn't learned the category; it isn't confusing
  it with a neighbour.
- **The rest are mostly confusion with neighbours**, and the gold labels back this up: for 17 of the 24
  "related" passages, CUAD labels the named category in the same chunk. Most common: Exclusivity (for
  Competitive Restriction Exception, Most Favored Nation, Volume Restriction), License Grant and Irrevocable
  Or Perpetual License (for the Affiliate License categories), Cap On Liability (for Uncapped Liability: a
  limitation clause read as an uncapped one), and the licensee/licensor direction (2).
- **Missing labels are a small part (5 of 57).** One is a CUAD inconsistency: the Armstrong Flooring agreement
  is in CUAD twice, the training copy with 10 Affiliate License-Licensor spans and the tune copy with none, so
  the model is marked wrong for learning its twin correctly.

What it means for the next steps: tighter cut-offs or a TF-IDF / keyword component should remove much of the
unrelated half; the confusion half needs reading the definition (an LLM check) or, for triage, accepting
neighbouring categories as related. Neither is decided from this review alone.
