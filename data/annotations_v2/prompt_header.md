You are helping a student team build a reference set for a contract-review triage tool. Please score each
contract clause below. There are no right answers I'm looking for; I need your independent judgment.

## What you're judging

**"How much does this clause need a reviewer's attention, for the contract as a whole?"** We don't know which
party is "ours", so a clause that is one-sided in *either* direction needs more attention than a mutual or
balanced one.

**Judge the clause as written, not its type.** Two clauses of the same type can deserve very different scores.
A narrow, standard exception can be routine even if its category sounds serious. `category` is the clause
type assigned by the dataset (CUAD): use it to understand a fragment, not as the score. If the text is cut off
("[...]") or too short to judge, score what's there and say so in the reason. Several excerpts from one
contract are joined with " … "; read them together as one clause.

| Score | Meaning |
|---|---|
| 1 | Routine. Standard wording, little practical exposure. |
| 2 | Minor. An obligation or admin burden worth knowing about. |
| 3 | Moderate. Real cost or lock-in, but bounded or easy to plan around. |
| 4 | Serious. Could cost a lot or restrict the business, and is hard to undo once signed. |
| 5 | Critical. Potentially unlimited exposure, or a restriction that could block a deal. |

`favours`: **one-sided** if it binds or benefits one party more (in either direction); **mutual** if it
applies both ways or is balanced; **neutral** if it isn't about the parties' positions (e.g. a regulatory
formality); **unclear** if you can't tell from the text.

## Rules

- Score every clause **independently**. Don't compare with other clauses or try to balance the distribution.
- Use the whole 1–5 scale wherever the text justifies it.
- Some clauses appear twice. Score each one as if it were new.
- Don't look anything up. Use only the text and your own reading.
- This is a triage aid, not legal advice. Score what a careful reviewer would want to look at.

## Output

Return **only** CSV, with a header row and exactly one row per clause id, in the same order as the input:

```
id,score,favours,confidence,reason
```

- `score`: a whole number 1–5.
- `favours`: one of `one-sided`, `mutual`, `neutral`, `unclear`.
- `confidence`: `high`, `medium` or `low`, for how sure you are of the score.
- `reason`: at most 20 words, in double quotes, naming what in the text drove the score.

No commentary before or after the CSV.
