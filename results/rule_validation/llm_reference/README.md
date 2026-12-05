# Outside-AI reference on tune clauses

**These are an AI model's scores, not people's.** They are a second, independent reference for the #37
question "do the rules agree with anyone?", not ground truth and not a basis for changing the rules.

## What was done

- **Sample** (`clauses.csv`): 72 gold CUAD clauses from the **tune** contracts, about 6 per category (half where a
  rule signal fired, half where none did), at most 2 per contract (46 contracts), plus 8 repeats placed far apart
  to check consistency. Random order, seed 0. Long clauses cut at 1,500 characters and marked `[...]`.
  The same draw is `python notebooks/rule_recalibration.py sample` (tested to match).
- **Blind:** the model saw only `id`, `category` and the clause text, with the instructions in
  `prompt_header.md`. It saw no rule scores, weights, signals or the #36 guide's "riskier when" table. The
  question and the 1–5 anchors are the #36 ones.
- **Model:** *not yet recorded (fill in the model and version).* Scores were returned on 2026-12-05, in two
  pastes of 40 clauses because of a paste limit. Each clause is scored on its own, so the split doesn't matter.
- **Pre-registered:** `analysis_plan.md` was written on 2026-12-04, before any scores were seen. `key.csv`
  (contracts, v1 rule scores, repeats) was never shown to the model.
- `ai_scores.csv` is the model's output exactly as returned (id, score, favours, confidence, reason).

Reproduce: `python results/rule_validation/llm_reference/analyse.py`

## Results (72 clauses; 95% intervals resample whole contracts, 2,000 reps)

| | Spearman | Weighted kappa |
|---|---|---|
| Rules v1 vs AI | 0.29 (0.08–0.50) | 0.25 (0.08–0.41) |
| Category weight only vs AI | 0.25 (0.05–0.44) | 0.22 (0.06–0.40) |
| *For comparison: rules v1 vs #36 consensus (validation)* | *0.27* | *0.28* |

- **Self-consistency:** the AI gave the same score to all 8 repeated clauses.
- **Signals vs weight only:** +0.04 (−0.09 to +0.17). Within noise, as in #37.
- **Level:** the rules are higher. The mean score is 3.15 for the rules and 2.67 for the AI. The rules put 28
  clauses in High, the AI 12.
- **Uncapped Liability:** the rules give 5, 5, 5, 5, 5, 4 and the AI 3, 3, 3, 2, 2, 3, matching the
  pre-registered expectation. Most of these clauses remove the cap only for fraud, gross negligence or
  confidentiality. That fits the train finding that 89% of the category's clauses are carve-outs.
- **Per category** (rules minus AI, n = 6 unless shown):

  | Rules score higher than the AI | | Rules score lower than the AI | |
  |---|---|---|---|
  | Uncapped Liability | +2.2 | Most Favored Nation (n = 2) | −1.0 |
  | Non-Compete | +1.3 | Anti-Assignment | −0.8 |
  | Ip Ownership Assignment | +1.2 | Liquidated Damages (n = 4) | −0.8 |
  | Renewal Term | +1.2 | Audit Rights | −0.7 |
  | Change Of Control | +1.0 | | |

- **Signal direction:** where a rule signal raised the score, the AI averaged the category weight (0.0). Where
  no signal fired, it averaged −0.72. So upward signals point the AI's way. Downward signals (−0.44) aren't
  clearly below "none".
- **Favours:** the AI averaged 3.05 on one-sided clauses (n = 41) and 2.22 on mutual ones (n = 27). The rules
  have no mutuality signal.

## Reading it

Two independent references (#36 on validation, this AI on tune) both put the rules at about 0.3, while each
reference is consistent with itself. So the weak agreement comes mostly from the rules: the score is in effect
the category weight, and some weights look too high for what the clauses usually say. **No weights were
changed.** These scores feed the team discussion in `docs/rule_recalibration_plan.md`. Rules v2 is set from
blind human scores on these same tune clauses (`data/annotations_v2/tune/`), so the AI and people can be
compared on identical text.
