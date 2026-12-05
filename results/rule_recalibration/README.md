# Rule recalibration (plan: docs/rule_recalibration_plan.md)

**Never paste anything from this folder into a model.** It holds what the prompts hide.

| File | What it is |
|---|---|
| `tune_key.csv` | For each tune sheet row: contract, v1 rule score, whether a rule signal fired, and which rows are repeats |
| `overlap_key.csv` | For each overlap row: the #36 clause it came from (`old_clause_id`), contract, v1 rule score |
| `tune/`, `overlap/` | Written by `rule_recalibration.py agreement`: agreement between models, self-consistency on repeats, consensus (median) |
| `proposed_rules_v2.json` | Written by `rule_recalibration.py apply`: proposed weights and the keep/drop decision for the text signals. Written into `risk_rules.py` as rules v2 after it runs |
