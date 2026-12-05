# Contract triage report: BUFFALOWILDWINGSINC\_06\_05\_1998-EX-10.3-FRANCHISE AGREEMENT

- **Review priority: Review first** (rank 1 of 82). 10 risk points (Review first from 8).
- **Risk points: 10** from 9 risk clause types found (3 High, 3 Medium).
- Clauses from: ModernBERT ensemble_top2 predictions with regex evidence sentences (saved, issue #32).
- Confidence = how often a clause like this (confirmed by its wording or not, model probability above or below 0.5) was really in the contract, on the tune contracts. Unconfirmed clauses show no evidence.

## Flagged clauses

| Category | Bucket | Score | Confidence | Why | Evidence |
|---|---|---|---|---|---|
| Ip Ownership Assignment | High | 5 | High (97%)<br>model 0.84 | +1: Transfers "all right, title and interest" ("…us or our designee, all right, title, and interest in and to your tele…"). | We will have the right, title and interest to any sign or sign faces bearing the Marks. … You hereby acknowledge that all telephone numbers used in the operation of the Franchised Restaurant constitute assets of the Franchised Restaurant; and upon termination or expiration of this Agreement you will assign to us or our designee, all right, title, and interest in and to your telephone numbers and … |
| Exclusivity | High | 4 | Low (42%)<br>model 0.38 | Unconfirmed: flagged by the model, but no wording typical of this clause was found in the flagged passage, so nothing could be read and the score is the base weight. | None found: read the flagged passage, about 6% through the contract. |
| Renewal Term | High | 4 | High (97%)<br>model 0.98 | +1: Renews automatically for further terms ("…new the franchise for two (2) successive terms equal to five (5) years…").<br>+1: Only one party holds the renewal right ("…AND RENEWAL … You have the right to renew the franchise for two (2) s…"). | TERM AND RENEWAL … You have the right to renew the franchise for two (2) successive terms equal to five (5) years each, providing you meet all of the following conditions: … Before the expiration date of this Agreement you must bring the Franchised Restaurant into full compliance with the specifications and standards then applicable for new or renewing Buffalo Wild Wings businesses and present us … |
| Most Favored Nation | Medium | 3 | Low (42%)<br>model 0.03 | Unconfirmed: flagged by the model, but no wording typical of this clause was found in the flagged passage, so nothing could be read and the score is the base weight. | None found: read the flagged passage, about 9% through the contract. |
| Non-Compete | Medium | 3 | High (97%)<br>model 0.81 | No riskier or less-risky signals found: score stays at the base weight. | IN TERM COVENANT NOT-TO-COMPETE. … POST TERM COVENANT NOT-TO-COMPETE. |
| Insurance | Medium | 3 | High (97%)<br>model 1.00 | +1: Requires naming the other party as additional insured ("…on. … We will be named an additional insured in such policy or policie…"). | INSURANCE … You will procure at your expense and maintain in full force and effect during the term of this Agreement, an insurance policy or policies protecting you, us and our designated affiliates, and their officers, directors, partners and employees against any loss, liability, personal injury, death, or property damage or expense whatsoever arising or occurring upon or in connection with the … |
| Anti-Assignment | Low | 2 | High (97%)<br>model 0.89 | +1: Also covers transfers by operation of law or by merger ("…share exchange, transfer by operation of law or otherwise, whether di…").<br>-1: Exception for affiliates or successors (including a buyer in a merger or sale) ("…ned; provided, this guaranty shall be binding upon your successors, as…"). | This Agreement and all rights hereunder can be assigned and transferred by us and, if so, shall be binding upon and inure to the benefit of our successors and assigns. … The term "Transfer" shall mean any sale, assignment, gift, pledge, mortgage or any other encumbrance, transfer by bankruptcy, transfer by judicial order, merger, consolidation, share exchange, transfer by operation of law or … |
| Audit Rights | Low | 2 | High (97%)<br>model 1.00 | +1: Audit can happen at any time ("…ve the right, at any time, to have an independent audit made of your…").<br>-1: Limited frequency (e.g. once a year) ("At our option, any such annual accounting may include an audit…"). | At our option, any such annual accounting may include an audit of the contributions and expenditures of the Fund prepared by an independent certified public accountant selected by us and prepared at the expense of the Fund. … We also have the right, at any time, to have an independent audit made of your books and records at our expense. |
| Notice Period To Terminate Renewal | Low | 2 | Low (42%)<br>model 0.31 | Unconfirmed: flagged by the model, but no wording typical of this clause was found in the flagged passage, so nothing could be read and the score is the base weight. | None found: read the flagged passage, about 6% through the contract. |

## Liability cap

No Cap On Liability clause found (see Missing protections).

## Missing protections

- No limitation of liability found — check.

## Also found (not risk-scored)

Agreement Date, Competitive Restriction Exception, Covenant Not To Sue, Document Name, Effective Date, Expiration Date, Governing Law, License Grant, Minimum Commitment, No-Solicit Of Customers, No-Solicit Of Employees, Non-Disparagement, Parties, Post-Termination Services, Price Restrictions, Revenue/Profit Sharing, Rofr/Rofo/Rofn, Third Party Beneficiary, Volume Restriction

---
*Triage aid, not legal advice. Scores come from the team's risk-factor table (`docs/risk_factors.md`). "Not found" can mean the model missed a clause.*
