# Contract triage report: BLACKSTONEGSOLONG-SHORTCREDITINCOMEFUND\_05\_11\_2020-EX-99.(K)(1)-SERVICE AGREEMENT

- **Review priority: Normal** (rank 40 of 82). 3 risk points (0 High clauses).
- **Risk points: 3** from 5 risk clause types found (0 High, 3 Medium).
- Clauses from: ModernBERT ensemble_top2 predictions with regex evidence sentences (saved, issue #32).
- Confidence = how often a clause like this (confirmed by its wording or not, model probability above or below 0.5) was really in the contract, on the tune contracts. Unconfirmed clauses show no evidence.

## Flagged clauses

| Category | Bucket | Score | Confidence | Why | Evidence |
|---|---|---|---|---|---|
| Change Of Control | Medium | 3 | Low (42%)<br>model 0.27 | Unconfirmed: flagged by the model, but no wording typical of this clause was found in the flagged passage, so nothing could be read and the score is the base weight. | None found: read the flagged passage, near “11. Termination.”, about 25% through the contract. |
| Uncapped Liability | Medium | 3 | Low (42%)<br>model 0.50 | Unconfirmed: flagged by the model, but no wording typical of this clause was found in the flagged passage, so nothing could be read and the score is the base weight. | None found: read the flagged passage, near “8. Limitation of Liability.”, about 18% through the contract. |
| Renewal Term | Medium | 3 | High (97%)<br>model 0.96 | +1: Renews automatically for further terms ("…d of the Initial Term, or any successive three-year term, this Agreeme…"). | Unless either party gives written notice of termination of this Agreement at least 60 days prior to the end of the Initial Term, or any successive three-year term, this Agreement shall automatically renew for successive additional three-year terms; provided, however, that this Agreement shall automatically terminate upon the dissolution of the client. |
| Notice Period To Terminate Renewal | Low | 2 | Medium (85%)<br>model 0.65 | Unconfirmed: flagged by the model, but no wording typical of this clause was found in the flagged passage, so nothing could be read and the score is the base weight. | None found: read the flagged passage, near “BLACKSTONE / GSO LONG-SHORT CREDIT INCOME FUND”, about 4% through the contract. |
| Anti-Assignment | Low | 1 | High (97%)<br>model 0.98 | -1: Exception for affiliates or successors (including a buyer in a merger or sale) ("…provided further that (i) consent is not required for an assignment to an affiliate…"). | (d) Assignment. … This Agreement shall be binding upon the parties hereto and their respective successors and assigns; provided that this Agreement may not be assigned, or otherwise transferred, in whole or in part, by either party without the prior written consent of the other party, which the other party will not unreasonably withhold, condition or delay; and provided further that (i) consent … |

## Liability cap

- Cap On Liability present but no amount or formula found — check.
- Confidence: High (97%), model 1.00
- Evidence: Limitation of Liability.

## Missing protections

- None.

## Also found (not risk-scored)

Agreement Date, Document Name, Effective Date, Expiration Date, Governing Law, Parties, Post-Termination Services

---
*Triage aid, not legal advice. Scores come from the team's risk-factor table (`docs/risk_factors.md`). "Not found" can mean the model missed a clause.*
