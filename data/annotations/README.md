# Risk annotations (issue #36)

Hand scores for the team validation set. **Annotators: read [docs/risk_annotation_guide.md](../../docs/risk_annotation_guide.md) first.**

| File | What it is |
|---|---|
| `clause_sample.csv` | The 76 clauses to score: gold CUAD spans from the validation contracts, up to 6 per risk-scored category, seed 0. Drawn with `python notebooks/risk_validation_set.py sample`. Don't edit. |
| `annotation_template.csv` | The same clauses with empty `risk_score`, `bucket` and `notes` columns. Copy it to `annotator_<name>.csv`. |
| `annotator_<name>.csv` | One file per annotator, filled in blind. |
| `tie_resolutions.csv` | Optional. Clauses whose majority bucket tied, with the bucket the team agreed on (`clause_id, bucket, note`). |

Cap On Liability isn't in the sample because the rules flag it without scoring it. `test.json` isn't used.
Results go to `results/risk_validation/` (see the script's docstring).
