# Rule recalibration (plan: docs/rule_recalibration_plan.md)

**Annotators: don't open this folder.** It holds what the annotation sheets hide.

| File | What it is |
|---|---|
| `tune_key.csv` | For each tune sheet row: contract, v1 rule score, whether a rule signal fired, and which rows are repeats |
| `overlap_key.csv` | For each overlap row: the #36 clause it came from (`old_clause_id`), contract, v1 rule score |
| `tune/`, `overlap/` | Written by `rule_recalibration.py agreement`: pairwise agreement, self-consistency, consensus (median) |
| `proposed_rules_v2.json` | Written by `rule_recalibration.py apply`: proposed weights and the keep/drop decision for the text signals. A proposal only; `risk_rules.py` is unchanged until the team freezes rules v2 |
