# Risk annotations v2: AI models, blind

**These are AI scores, not people's.** How to run the models: [docs/risk_annotation_guide_v2.md](../../docs/risk_annotation_guide_v2.md).

| File | What it is |
|---|---|
| `prompt_header.md` | The instructions every model gets |
| `worked_examples.csv` | 15 **train** clauses, 3 per score level, chosen and scored by an AI model; shown in every prompt |
| `models.csv` | One row per model run: `name, model, version, run_date, notes`. Every `ai_<name>.csv` must be listed |
| `tune/`, `overlap/` | Per set: `annotation_template.csv` (the clauses: id, category, text), `prompt_part*.md` (what to paste), and `ai_<name>.csv` (each model's answer, exactly as returned) |

| Set | Clauses | Purpose |
|---|---|---|
| `tune/` | 72 tune clauses + 8 repeats | Set the rules v2 weights (plan section 4) |
| `overlap/` | 26 of the 76 #36 validation clauses, renumbered | Check the old #36 files against blind models, once, at the end |

The sheets and prompts show no rule output. Which contract each clause comes from, its v1 rule score and which
rows are repeats are in `results/rule_recalibration/`; never paste anything from there into a model.

Drawn with `python notebooks/rule_recalibration.py sample` (seed 0), which refuses to redraw once any
`ai_*.csv` exists. Prompts: `python notebooks/rule_recalibration.py prompt`.
