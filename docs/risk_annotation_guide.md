# Risk annotation guide (issue #36)

You'll score **76 real contract clauses** from the validation contracts for how much they need a reviewer's
attention. It takes about an hour. Your scores and everyone else's become the reference that the risk rules
are checked against in #37.

## Before you start: stay blind

The goal is to measure *your* judgment, independent of the rules and of each other. So until everyone has
handed in:

- **Don't** open `notebooks/risk_rules.py`, `results/risk_rules/`, `results/risk_validation/`,
  `docs/risk_bucket_thresholds.md`, or the weight column of `docs/risk_factors.md`. (The weights are what we're testing.)
- **Don't** run or browse the Streamlit demo (`notebooks/demo_app.py`, `docs/demo.md`). It shows the rules' scores
  and reasons for the same validation contracts these clauses come from.
- **Don't** discuss specific clauses with other annotators. Questions about the *guide* are fine. Post them in
  the team channel so everyone gets the same answer.
- Ideally, annotators didn't write the rules or the risk-factor table.

## Steps

1. Copy `data/annotations/annotation_template.csv` to `data/annotations/annotator_<yourname>.csv`
   (e.g. `annotator_isabella.csv`). Excel or Google Sheets is fine; save as CSV.
2. For each row, read `category` and `evidence_text`, then fill in:
   - `risk_score`: a whole number **1–5** (table below)
   - `bucket`: **Low**, **Medium** or **High** (table below)
   - `notes` (optional): a few words on anything that drove your score, or "unsure"
3. Don't change `clause_id`, delete rows or reorder columns. Every row needs a score and a bucket.
4. Commit your file on a branch, or send it to Isabella.

## What you're judging

**"How much does this clause need a reviewer's attention?"** for the contract as a whole, not for one side.
CUAD doesn't tell us which party is "ours", so a clause that is one-sided in *either* direction is riskier
than a mutual one. Judge only the text shown. If the text is too short to judge, score what's there and
write "too little text" in `notes`.

| Score | Meaning |
|---|---|
| 1 | Routine. Standard wording, little practical exposure. |
| 2 | Minor. An obligation or admin burden worth knowing about. |
| 3 | Moderate. Real cost or lock-in, but bounded or easy to plan around. |
| 4 | Serious. Could cost a lot or restrict the business, and is hard to undo once signed. |
| 5 | Critical. Potentially unlimited exposure, or a restriction that could block a deal. |

| Bucket | What a reviewer should do |
|---|---|
| High | Read this before the contract is signed or renewed. Escalate if unclear. |
| Medium | Read during normal review. |
| Low | Skim. Fine unless something else looks off. |

Score and bucket usually line up (1–2 Low, 3 Medium, 4–5 High), but they don't have to. Give the bucket you'd
actually act on.

## What makes a clause riskier or less risky

From the team's risk-factor table (`docs/risk_factors.md`, sources there). Use these as prompts, together with
your own reading. They aren't a checklist to count.

| Category | Riskier when | Less risky when |
|---|---|---|
| Uncapped Liability | Broad carve-outs from the cap (indemnification, confidentiality, IP, data breach); "unlimited", "shall not apply to" | Carve-outs only for fraud, gross negligence, wilful misconduct; a higher "super cap" instead of none |
| Change Of Control | Termination at "sole discretion"; no time window; "indirect" ownership triggers; clawback or accelerated payment | Notice only; consent "not to be unreasonably withheld"; fixed exercise window |
| Anti-Assignment | Covers transfers "by operation of law" or by merger; consent at the other side's discretion | Consent "not unreasonably withheld"; exceptions for affiliates or successors |
| Non-Compete | Broad scope; long duration; wide or worldwide geography; continues after termination | Narrow scope tied to the contract; short duration |
| Exclusivity | "exclusive", "sole", "all requirements"; one-way; survives termination | Mutual; limited territory, product or time |
| Termination For Convenience | Only one party may terminate; short notice; no termination fee | Mutual right; long notice; minimum term; termination fee |
| Renewal Term | "automatically renew", "successive"; renewal right held by one party only | Renewal needs both parties' agreement |
| Notice Period To Terminate Renewal | Long deadline (90+ days), easy to miss | 30 days or less |
| Ip Ownership Assignment | "all right, title and interest"; "work made for hire"; covers improvements or background IP | Limited to deliverables made from the other party's materials |
| Most Favored Nation | Short, open-ended wording; no defined comparison group | Says exactly which products and customers are compared |
| Liquidated Damages | Large fixed amounts; payable for minor breaches; reads as a penalty | Reasonable formula; capped |
| Insurance | High required coverage; "additional insured" requirements | Standard coverage types and amounts |
| Audit Rights | "at any time"; "without prior notice"; no frequency or scope limit | Once a year; advance notice; defined scope |

Several spans from one contract are joined with " … ". Read them together as one clause.

## After everyone hands in

Isabella runs `python notebooks/risk_validation_set.py analyze`. It checks every file, measures agreement
between annotators, builds the consensus (median score, majority bucket) and lists where the rules disagree
with it. Majority-bucket ties are settled by discussion and recorded in `data/annotations/tie_resolutions.csv`.

**Keep in mind:** none of us are lawyers. Agreement shows the rules match the team's shared judgment, not that
they're legally right.
