# Risk annotations (issue #36)

Hand scores for the team validation set. **Annotators: read [docs/risk_annotation_guide.md](../../docs/risk_annotation_guide.md) first.**

| File | What it is |
|---|---|
| `clause_sample.csv` | The 76 clauses to score: gold CUAD spans from the validation contracts, up to 6 per risk-scored category, seed 0. Drawn with `python notebooks/risk_validation_set.py sample`. Don't edit. |
| `annotation_template.csv` | The same clauses with empty `risk_score`, `bucket` and `notes` columns. Copy it to `annotator_<name>.csv`. |
| `annotator_<name>.csv` | One file per annotator, filled in blind. |
| `tie_resolutions.csv` | Optional. Clauses whose majority bucket tied, with the bucket the team agreed on (`clause_id, bucket, note`). |

Cap On Liability isn't in the sample because the rules flag it without scoring it. `test.json` isn't used.

## Who annotated (read before using the results)

| File | Annotator | Blind to the rules? |
|---|---|---|
| `annotator_balanced.csv`, `annotator_cautious_counsel.csv`, `annotator_commercial_ops.csv` | Anonymous annotators, received 2026-12-01. Where the files came from wasn't verified. | Unknown. Their scores closely track `ai_reference_claude.csv` (see `results/risk_validation/provenance_check.csv`). |
| `ai_reference_claude.csv` | **An AI model (Claude), not a person.** Written by reading each clause, with a short reason in `notes`. | **No.** It had read `risk_rules.py`, the risk-factor weights and the bucket cutoffs beforehand, so its scores may lean toward the rules. |

The AI file is deliberately **not** named `annotator_*.csv`, so `analyze` leaves it out of the agreement numbers
and the consensus. It's kept only as an optional side comparison. Only independent human annotations belong in
`annotator_<name>.csv` files.
Results go to `results/risk_validation/` (see the script's docstring).
