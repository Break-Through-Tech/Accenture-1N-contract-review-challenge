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

Read these before you start, to calibrate the scale. They are **train** clauses, which aren't in your
sheets. They were chosen and scored by an AI model, given the same question and scale as you
(`data/annotations_v2/worked_examples.csv`).

### Score 1

**Uncapped Liability** (mutual)

> EXCEPT FOR BREACH OF CONFIDENTIALITY OBLIGATION HEREUNDER, AND TO THE EXTENT PERMITTED BY APPLICABLE LAW, IN NO EVENT SHALL EITHER PARTY BE LIABLE FOR SPECIAL, PUNITIVE, INDIRECT, INCIDENTAL OR CONSEQUENTIAL DAMAGES, INCLUDING WITHOUT LIMITATION LOSS OF USE, DATA OR LOST PROFITS, EVEN IF IT HAS BEEN ADVISED OF THE POSSIBILITY OF SUCH DAMAGES, WHETHER UNDER THIS AGREEMENT, IN TORT OR OTHERWISE.

*Why 1:* Mutual exclusion of indirect damages; the only carve-out is the standard one for confidentiality breach.

**Renewal Term** (mutual)

> This Agreement shall be automatically renewed for successive one year periods unless either party gives written notice of termination to the other party at least thirty (30) days prior to the date of expiration.

*Why 1:* Mutual one-year auto-renewal; either party can exit with 30 days' notice.

**Anti-Assignment** (mutual)

> This Agreement may not be assigned by either party without the express written consent of the other party, which approval will not be unreasonably withheld or delayed, except that either party may (without consent but with notice to the other party) assign this Agreement in its entirety to any successor in the event of a Change of Control of such party.

*Why 1:* Mutual consent, not unreasonably withheld, plus free assignment to a successor on change of control.

### Score 2

**Non-Compete** (one-sided)

> Wade represents and warrants that during the Term and in the Territory, neither Wade nor any of his agents, representatives or employees will solicit, initiate, or encourage any proposal for an endorsement by Wade of any Innerwear to commence during the Term, or participate in any discussions or negotiations for the same.

*Why 2:* Wade is barred only from seeking rival innerwear endorsements during the Term; narrow and typical.

**Insurance** (one-sided)

> FCC agrees to provide $5,000,000 of commercial liability insurance in support of this indemnity which names Flotek as additional insured, with waiver of subrogation

*Why 2:* Fixed $5M liability cover naming Flotek, with subrogation waiver; a set cost to budget.

**Termination For Convenience** (mutual)

> The Company may terminate Consultant's engagement at any time by giving Consultant 60 days prior written Notice of the termination. … The Consultant may voluntarily terminate the Consultant's engagement with the Company at any time by giving the Company 120 days prior written Notice of the termination.

*Why 2:* Either side may exit; Consultant needs 120 days' notice versus Company's 60, a mild asymmetry.

### Score 3

**Liquidated Damages** (one-sided)

> The Exit Fee shall be paid by Affiliate immediately prior to the assignment or Transfer of Merchants and/or its net revenue. The amount of the Exit Fee during and following the termination of this Agreement shall be defined as the following: (1) the aggregate sum, per transferring merchant, equal to eighteen (18) months net recurring revenue normally paid to Affiliate under the compensation terms of this Agreement to a maximum of $250,000.

*Why 3:* Exit fee of 18 months' revenue per transferring merchant, but capped at $250,000.

**Audit Rights** (one-sided)

> Equidata may audit, at Equidata's expense, the Marketing Affiliate's marketing, practices and activities for the purpose of assuring compliance with this Agreement. … Equidata reserves the right to site inspect Marketing Affiliate's physical location of business at any time.

*Why 3:* Equidata may audit practices and inspect premises at any time, with no notice or frequency limit.

**Notice Period To Terminate Renewal** (mutual)

> The Term shall automatically renew thereafter for successive 5-year terms unless either party provides prior written notice of termination not less than 90 days prior to the end of such five-year term.

*Why 3:* Missing the 90-day notice locks both parties into another five years; mutual and easy to diarise.

### Score 4

**Most Favored Nation** (one-sided)

> The Sponsor acknowledges that Racing has arranged and may arrange in the future for other sponsors for the Racing Team. Racing agrees that, during the term of this Agreement, (i) Sponsor shall have the right to approve or disapprove any additional sponsor identified by Racing, and (ii) unless another proposed sponsor has agreed to pay a sponsorship fee that exceeds the amount paid by Sponsor, no other sponsor shall receive any benefit of greater value (including either an equivalent or a more prominent use of another sponsor's name, logo or other identifying information) than the Benefits provided to the Sponsor hereunder.

*Why 4:* Sponsor can veto every other sponsor and caps their benefits, limiting Racing's revenue all Term.

**Ip Ownership Assignment** (one-sided)

> PACIFICAP ENTERTAINMENT AGREES that all television shows, DVD Magazines, Internet Streaming Video Television Shows, Television Shorts, Radio Shows, Radio Shorts, Cell Phone Video Clips, Caller ID Video Clips, Promotional Commercials, Websites, Streaming Video Commercials, Streaming Video Highlight Shows, 24 Hour Nostalgia Sports Network, DVD Program Package, Television Show Series, stock footage library, and print promotional posters, created and or produced with any content provided by PACIFICAP ENTERTAINMENT are wholly owned by THE HENRY FILM AND ENTERTAINMENT CORPORATION.

*Why 4:* Everything made with any Pacificap content becomes Henry's; broad one-way IP transfer.

**Exclusivity** (one-sided)

> Party A grants all-round exclusive rights to Party B to construct, maintain and operate the Cooperation channel. … During the term of this Agreement, Party B and its affiliates will be the exclusive cooperator of Party A's real estate and home furnishing cooperation channel. … Party B and its affiliates will be the exclusive provider of real estate and home furnishing information, products and data in Party A's real estate and home furnishing channel.

*Why 4:* All-round exclusivity: Party B is sole operator and sole content provider for the channel, no carve-outs.

### Score 5

**Non-Compete** (one-sided)

> During the Term, neither Company nor any of its Affiliates (including, for the avoidance of doubt, any Third Party that becomes an Affiliate of Company after the Effective Date) shall, alone or in collaboration with any Third Party, market, promote, sell, distribute or otherwise commercialize in the Territory any Competing Product without the prior written consent of Janssen.

*Why 5:* Binds future Affiliates, including acquirers, against Competing Products; could block a sale of Company.

**Anti-Assignment** (one-sided)

> Any sale, transfer or other conveyance of all or any part of the stock in, or assets of, Licensor in violation of this Section shall be null and void.

*Why 5:* Voids any sale of Licensor's stock or assets, even partial; can block an acquisition or financing.

**Change Of Control** (one-sided)

> Licensor may terminate this Agreement by providing prior written notice to Licensee upon the occurrence of a Change of Control. … This Agreement and any rights or authority granted hereunder shall not be assigned or transferred by either Party, including by operation of law, merger or otherwise, without the express written consent of the other Party, provided that Licensor may assign this Agreement without consent to any of its Affiliates and Licensee may assign this Agreement without consent to SINA Leju or an Affiliate of Licensee that is controlled by SINA Leju.

*Why 5:* Licensor may end the licence on any Change of Control; Licensee mergers need consent.

## After everyone hands in

`python notebooks/rule_recalibration.py agreement` checks every file and measures how well annotators agree
with each other and with themselves, **before** anyone looks at the rules. None of us are lawyers: agreement
shows a shared reading, not legal correctness.
