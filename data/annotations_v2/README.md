# Blind risk annotations, v2

**Annotators: read [docs/risk_annotation_guide_v2.md](../../docs/risk_annotation_guide_v2.md) first, and nothing
else in the repository.**

| Folder | Clauses | Purpose |
|---|---|---|
| `tune/` | 72 tune clauses + 8 repeats | Set the rules v2 weights (plan section 4) |
| `overlap/` | 26 of the 76 #36 validation clauses, renumbered | Check the old #36 files against blind people, once, at the end |

Each folder has an `annotation_template.csv` (clause_id, category, clause_text, and empty risk_score, favours,
notes). Copy it to `annotator_<name>.csv` in the same folder. The sheets show no rule output. Which contract
each clause comes from, its v1 rule score and which rows are repeats are in `results/rule_recalibration/`,
which annotators must not open.

Drawn with `python notebooks/rule_recalibration.py sample` (seed 0). The command refuses to redraw once any
`annotator_*.csv` exists. Only people's files belong in `annotator_*.csv`; AI output goes elsewhere, labelled.
