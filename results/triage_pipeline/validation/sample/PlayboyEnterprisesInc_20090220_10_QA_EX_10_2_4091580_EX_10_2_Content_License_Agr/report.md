# Contract triage report: PlayboyEnterprisesInc\_20090220\_10-QA\_EX-10.2\_4091580\_EX-10.2\_Content License Agreement\_ Marketing Agreement\_ Sales-Purchase Agreement1

- **Review priority: Review first** (rank 1 of 82). 11 risk points (Review first from 8).
- **Risk points: 11** from 12 risk clause types found (2 High, 6 Medium).
- Clauses from: saved ModernBERT ensemble_top2 probabilities with regex evidence sentences.
- Confidence = how often a clause like this (confirmed by its wording or not, model probability above or below 0.5) was really in the contract, on the tune contracts. Unconfirmed clauses show no evidence.

## Flagged clauses

| Category | Bucket | Score | Confidence | Why | Evidence |
|---|---|---|---|---|---|
| Ip Ownership Assignment | High | 5 | High (97%)<br>model 0.98 | +1: Transfers "all right, title and interest" ("…y assigns to Client all right, title and interest, including all righ…").<br>+1: Covers improvements, modifications or background IP ("…to each and every Authorized Modification, and EFS agrees to cooperate…").<br>Signals add up to +2; score limited to 5 (net change at most ±2, score within 1-5). | (i) Client shall own all content produced pursuant to Section 1.1(f) (whether or not actually used), and EFS hereby assigns to Client all right, title and interest, including all rights in copyright, in and to the photographs and materials, and agrees to cooperate with all reasonable requests by Client, and take all reasonable actions, to effect or perfect such assignment. … EFS hereby … |
| Exclusivity | High | 4 | High (97%)<br>model 0.89 | No riskier or less-risky signals found: score stays at the base weight. | \*\*\*\*\* (b) In EFS' discretion, EFS Produced Merchandise may be created in any product categories where there is no exclusivity conflict with a Client Licensee, as set forth in Exhibit 7 … Exclusive Merchandise. … Subject to Client's prior written approval in each case, EFS shall have the right to work with Client's manufacturers for the production of Merchandise that will be designed and offered … |
| Change Of Control | Medium | 3 | Medium (85%)<br>model 0.76 | Unconfirmed: flagged by the model, but no wording typical of this clause was found in the flagged passage, so nothing could be read and the score is the base weight. | None found: read the flagged passage, about 85% through the contract. |
| Most Favored Nation | Medium | 3 | Low (54%)<br>model 0.16 | Unconfirmed: flagged by the model, but no wording typical of this clause was found in the flagged passage, so nothing could be read and the score is the base weight. | None found: read the flagged passage, about 12% through the contract. |
| Non-Compete | Medium | 3 | Low (54%)<br>model 0.23 | Unconfirmed: flagged by the model, but no wording typical of this clause was found in the flagged passage, so nothing could be read and the score is the base weight. | None found: read the flagged passage, about 26% through the contract. |
| Uncapped Liability | Medium | 3 | Medium (85%)<br>model 0.52 | Unconfirmed: flagged by the model, but no wording typical of this clause was found in the flagged passage, so nothing could be read and the score is the base weight. | None found: read the flagged passage, about 82% through the contract. |
| Insurance | Medium | 3 | High (97%)<br>model 1.00 | +1: High required coverage ($5 million or more) ("$6,000,000"). | (m) Insurance. … EFS shall maintain at all times during the Term of this Agreement insurance as provided below and shall name Client, its parent company, subsidiaries and affiliated entities and their respective officers, directors, shareholders, agents and employees as additional insureds to the extent of indemnity provided herein under its liability policies as follows: (i) Commercial general … |
| Renewal Term | Medium | 3 | High (97%)<br>model 0.94 | +1: Renews automatically for further terms ("This Agreement shall automatically renew for an additional period…"). | This Agreement shall automatically renew for an additional period of three (3) years (such renewal and each subsequent renewal shall be defined as a "Renewal Term") provided that EFS achieves Net Merchandise Sales of at least \*\*\*\*\* during the fourth year following launch of the first Website. … In such event, the annual Minimum Royalty during the Renewal Term, if any, shall be equal to the … |
| Audit Rights | Low | 2 | High (97%)<br>model 1.00 | No riskier or less-risky signals found: score stays at the base weight. | Client reserves the right to periodically audit EFS' customer lists to ensure compliance with this Section 5.4 provided, however, that any such audit shall be performed at the offices of EFS (or at such other location(s) as EFS' customer lists may be held) and conducted in such a manner so as to preserve EFS' customer lists as a trade secret. … Reports pursuant to this Section 6.10(a) shall be … |
| Notice Period To Terminate Renewal | Low | 2 | Medium (85%)<br>model 0.54 | Unconfirmed: flagged by the model, but no wording typical of this clause was found in the flagged passage, so nothing could be read and the score is the base weight. | None found: read the flagged passage, about 73% through the contract. |
| Termination For Convenience | Low | 2 | Low (54%)<br>model 0.12 | Unconfirmed: flagged by the model, but no wording typical of this clause was found in the flagged passage, so nothing could be read and the score is the base weight. | None found: read the flagged passage, about 73% through the contract. |
| Anti-Assignment | Low | 1 | High (97%)<br>model 0.99 | +1: Also covers transfers by operation of law or by merger ("…or encumbered by EFS or by operation of law; provided, however, that…").<br>-1: Consent not to be unreasonably withheld ("…ment hereunder shall not be unreasonably withheld or delayed.").<br>-1: Exception for affiliates or successors (including a buyer in a merger or sale) ("…provided, however, that EFS may assign this Agreement to an acquirer…"). | Assignment. … Notwithstanding the foregoing, this Agreement and all rights and duties hereunder shall not, without the prior written consent of Client, in any manner be assigned, mortgaged, licensed, or otherwise transferred or encumbered by EFS or by operation of law; provided, however, that EFS may assign this Agreement to an acquirer of all or substantially all of its assets without Client's … |

## Liability cap

- Cap On Liability present but no amount or formula found — check.
- Confidence: High (97%), model 1.00
- Evidence: Limitation of Liability.

## Missing protections

- None.

## Also found (not risk-scored)

Agreement Date, Competitive Restriction Exception, Covenant Not To Sue, Document Name, Effective Date, Expiration Date, Governing Law, License Grant, Minimum Commitment, No-Solicit Of Customers, Non-Transferable License, Parties, Price Restrictions, Revenue/Profit Sharing, Rofr/Rofo/Rofn, Volume Restriction

---
*Triage aid, not legal advice. Scores come from the team's risk-factor table (`docs/risk_factors.md`). "Not found" can mean the model missed a clause.*
