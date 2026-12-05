# Risk annotation guide, v2 (blind)

You'll score contract clauses for how much they need a reviewer's attention. Your scores set the weights of
the risk rules, so they have to be **your own judgment**, made without knowing what the rules say.

There are two sheets:

| Sheet | Clauses | About |
|---|---|---|
| `data/annotations_v2/tune/annotation_template.csv` | 80 | 80 minutes |
| `data/annotations_v2/overlap/annotation_template.csv` | 26 | 25 minutes |

## Stay blind (until everyone has handed in)

- **Don't open** `notebooks/`, `results/`, `docs/risk_factors.md`, `docs/risk_annotation_guide.md` (v1),
  `docs/risk_bucket_thresholds.md`, `docs/rule_recalibration_plan.md`, or the Streamlit demo. They show the
  rules, their scores or the old annotations.
- **Don't use an AI model** (ChatGPT, Claude, Copilot, …) to read or score clauses.
- **Don't discuss clauses** with other annotators. Questions about this guide go in the team channel, so
  everyone gets the same answer.
- Some clauses appear twice. That's on purpose; score each time as if new, without scrolling back.

## Steps

1. Copy each template to `annotator_<yourname>.csv` in the same folder, e.g.
   `data/annotations_v2/tune/annotator_isabella.csv`. Excel or Google Sheets is fine; save as CSV.
2. For every row, read `category` and `clause_text`, then fill in:
   - `risk_score`: a whole number **1–5** (table below);
   - `favours`: `one-sided`, `mutual`, `neutral` or `unclear`;
   - `notes` (optional): a few words on what drove your score, or "unsure".
3. Don't change `clause_id`, delete rows or reorder columns.
4. Commit your files on a branch, or send them to the person collecting them.

## What you're judging

**"How much does this clause need a reviewer's attention, for the contract as a whole?"** CUAD doesn't say
which party is ours, so a clause that is one-sided in *either* direction needs more attention than a mutual one.

**Judge the clause as written, not its type.** Two clauses of the same type can deserve very different scores.
A narrow, standard exception can be routine even if its category sounds serious. Use `category` to understand
a fragment, not as the score. If the text is cut off (`[...]`) or too short, score what's there and say so in
`notes`. Several excerpts from one contract are joined with " … "; read them together.

| Score | Meaning |
|---|---|
| 1 | Routine. Standard wording, little practical exposure. |
| 2 | Minor. An obligation or admin burden worth knowing about. |
| 3 | Moderate. Real cost or lock-in, but bounded or easy to plan around. |
| 4 | Serious. Could cost a lot or restrict the business, and is hard to undo once signed. |
| 5 | Critical. Potentially unlimited exposure, or a restriction that could block a deal. |

Use the whole scale wherever the text justifies it, and score each clause on its own. Don't try to balance
the scores.

`favours`: **one-sided** if it binds or benefits one party more (in either direction); **mutual** if it applies
both ways or is balanced; **neutral** if it isn't about the parties' positions (e.g. a regulatory formality);
**unclear** if you can't tell from the text.

## Worked examples

*To be added by the team before the sheets go out: 3 clauses per score level, taken from **train** contracts
(never tune, validation or test), each with a one-line reason. See the plan's launch checklist.*

## After everyone hands in

`python notebooks/rule_recalibration.py agreement` checks every file and measures how well annotators agree
with each other and with themselves, **before** anyone looks at the rules. None of us are lawyers: agreement
shows a shared reading, not legal correctness.
