# Contract triage report: ADMA BioManufacturing, LLC -  Amendment \#3 to Manufacturing Agreement 

- **Review priority: Low** (rank 74 of 82). 1 risk points, no High clause and no missing protection.
- **Risk points: 1** from 2 risk clause types found (0 High, 1 Medium).
- Clauses from: ModernBERT ensemble_top2 predictions with regex evidence sentences (saved, issue #32).
- Confidence = how often a clause like this (confirmed by its wording or not, model probability above or below 0.5) was really in the contract, on the tune contracts. Unconfirmed clauses show no evidence.

## Flagged clauses

| Category | Bucket | Score | Confidence | Why | Evidence |
|---|---|---|---|---|---|
| Uncapped Liability | Medium | 3 | Low (42%)<br>model 0.39 | Unconfirmed: flagged by the model, but no wording typical of this clause was found in the flagged passage, so nothing could be read and the score is the base weight. | None found: read the flagged passage, about 64% through the contract. |
| Liquidated Damages | Low | 2 | High (97%)<br>model 0.80 | -1: Says it is a reasonable estimate, not a penalty ("…as liquidated damages, and not a penalty, amounting to $\[\*\*\*\] (\[\*\*\*\]…"). | Should ADMA fail to supply a minimum of \[\*\*\*\] Batches of Product (the "Minimum Volume") of Product during the time period as specified in this Amendment \#3, ADMA agrees that Sanofi Pasteur shall be entitled to obtain from ADMA as liquidated damages, and not a penalty, amounting to $\[\*\*\*\] (\[\*\*\*\]) USD. … ADMA accepts and declares that the amount of the liquidated damages is a fair and equitable … |

## Liability cap

- Excludes some types of damages (e.g. consequential) but no maximum amount or formula was found — check.
- Confidence: High (97%), model 1.00
- Evidence: The Parties further agree to amend Section 6.5 of the Agreement as follows: (a) The liability cap set forth under section 6.5 is hereby amended to adapt to the provisions of this Amendment \#3 and is therefore set at "\[\*\*\*\]" instead of "\[\*\*\*\]". … In consideration of the foregoing, Section 6.5 is deleted in its entirety and replaced by the following: 6.5 Limitation of Liability: In no event shall …

## Missing protections

- None.

## Also found (not risk-scored)

Document Name, Minimum Commitment, Parties

---
*Triage aid, not legal advice. Scores come from the team's risk-factor table (`docs/risk_factors.md`). "Not found" can mean the model missed a clause.*
