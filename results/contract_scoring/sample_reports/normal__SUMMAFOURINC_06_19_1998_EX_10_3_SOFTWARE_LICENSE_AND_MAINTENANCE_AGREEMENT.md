# Contract triage report: SUMMAFOURINC\_06\_19\_1998-EX-10.3-SOFTWARE LICENSE AND MAINTENANCE AGREEMENT

- **Review priority: Normal** (rank 47 of 82). 4 risk points (1 High clause).
- **Risk points: 4** from 4 risk clause types found (1 High, 1 Medium).
- Clauses from: ModernBERT ensemble_top2 predictions with regex evidence sentences (saved, issue #32).

## Flagged clauses

| Category | Bucket | Score | Why | Evidence |
|---|---|---|---|---|
| Uncapped Liability | High | 5 | +1: Liability for IP infringement is carved out of the cap ("…claim, suit or proceeding for infringement of any third party's pate…").<br>Signals add up to +1; score limited to 5 (net change at most ±2, score within 1-5).<br>Model confidence is low (0.41) — confirm this clause is really there.<br>**Evidence is a best guess:** no wording typical of this clause was found in the flagged passage, so read the contract there. | adjudicatively determined to be, or in either party's reasonable opinion will be, the subject of any claim, suit or proceeding for infringement of any third party's patent, copyright or trade secret in any country, or if the distribution of use of the Licensed Technology is enjoined, then D2 may, at D2's sole option and expense, (i) obtain for LICENSEE and its distributors, resellers and … |
| Termination For Convenience | Medium | 3 | No riskier or less-risky signals found: score stays at the base weight.<br>**Evidence is a best guess:** no wording typical of this clause was found in the flagged passage, so read the contract there.<br>Model probability 0.80. | D2 agrees to indemnify and hold LICENSEE harmless against any cost, loss, liability, or expense (including attorney's fees) arising out of any breach of D2's warranties hereunder, or out of third party claims against LICENSEE alleging that the Licensed Technology, or LICENSEE's use or distribution of the Licensed Technology as set forth in this Agreement, infringes any third party's patent, trade … |
| Anti-Assignment | Low | 1 | -1: Exception for affiliates or successors (including a buyer in a merger or sale) ("…except by operation of law or other corporate reorganization) hereunder without the prior written consent of the other party, which shall not be unreasonable withheld, provided, that any party shall have the right to assign its rights, obligations and privileges hereunder to a successor in business or an acquirer…").<br>Model probability 1.00. | 15.7 Assignment. … No party may assign any of its rights, obligations or privileges (except by operation of law or other corporate reorganization) hereunder without the prior written consent of the other party, which shall not be unreasonable withheld, provided, that any party shall have the right to assign its rights, obligations and privileges hereunder to a successor in business or an acquirer … |
| Audit Rights | Low | 1 | -1: Limited frequency (e.g. once a year) ("…notice, provided that (i) no more than one such audit may be made in…").<br>-1: Notice required before an audit ("…vance by Licensee, upon thirty days written notice, provided that (i)…").<br>Signals add up to -2; score limited to 1 (net change at most ±2, score within 1-5).<br>Model probability 1.00. | D2 may audit such records by engaging an independent public audit firm, approved in advance by Licensee, upon thirty days written notice, provided that (i) no more than one such audit may be made in any twelve month period, (ii) D2 may only audit LICENSEE's records for a particular time period once, and (iii) D2 shall be responsible for ensuring that the auditor executes and abides by LICENSEE's … |

## Liability cap

- Cap On Liability present but no amount or formula found — check.
- Evidence: LIMITATION OF LIABILITY

## Missing protections

- None.

## Also found (not risk-scored)

Affiliate License-Licensee, Affiliate License-Licensor, Agreement Date, Document Name, Effective Date, Expiration Date, Governing Law, Irrevocable Or Perpetual License, License Grant, Minimum Commitment, Non-Transferable License, Parties, Source Code Escrow, Volume Restriction, Warranty Duration

---
*Triage aid, not legal advice. Scores come from the team's risk-factor table (`docs/risk_factors.md`). "Not found" can mean the model missed a clause.*
