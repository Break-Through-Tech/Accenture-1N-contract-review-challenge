# Contract triage report: FuseMedicalInc\_20190321\_10-K\_EX-10.43\_11575454\_EX-10.43\_Distributor Agreement

- **Review priority: Normal** (rank 48 of 82). 4 risk points (1 High clause).
- **Risk points: 4** from 5 risk clause types found (1 High, 2 Medium).
- Clauses from: ModernBERT ensemble_top2 predictions with regex evidence sentences (saved, issue #32).
- Confidence = how often a clause like this (confirmed by its wording or not, model probability above or below 0.5) was really in the contract, on the tune contracts. Unconfirmed clauses show no evidence.

## Flagged clauses

| Category | Bucket | Score | Confidence | Why | Evidence |
|---|---|---|---|---|---|
| Change Of Control | High | 4 | Low (43%)<br>model 0.30 | Unconfirmed: flagged by the model, but no wording typical of this clause was found in the flagged passage, so nothing could be read and the score is the base weight. | None found: read the flagged passage. |
| Renewal Term | Medium | 3 | Low (43%)<br>model 0.45 | Unconfirmed: flagged by the model, but no wording typical of this clause was found in the flagged passage, so nothing could be read and the score is the base weight. | None found: read the flagged passage. |
| Insurance | Medium | 3 | High (98%)<br>model 1.00 | +1: High required coverage ($5 million or more) ("$10 million"). | Product liability and insurance … The Supplier shall add the distributor to their current insurance certificate. … 10.3 During the Term, the Supplier shall maintain product liability insurance with a reputable insurer of no less than AU$10 million for any one occurrence for any and all liability (however arising) for a claim that the Products are faulty or defective. … The Supplier shall provide … |
| Anti-Assignment | Low | 2 | High (98%)<br>model 1.00 | No riskier or less-risky signals found: score stays at the base weight. | (n) Without affecting any other rights that it may be entitled to, the Supplier may give notice in writing to the Distributor terminating this agreement immediately if the Distributor purports to assign its rights or obligations under this agreement to an entity that is not (1) affiliated with, (2) related to, or (3) sharing common ownership with the Distributor (a Permitted Assignee). … … |
| Audit Rights | Low | 2 | Medium (86%)<br>model 0.91 | Unconfirmed: flagged by the model, but no wording typical of this clause was found in the flagged passage, so nothing could be read and the score is the base weight. | None found: read the flagged passage. |

## Liability cap

No Cap On Liability clause found (see Missing protections).

## Missing protections

- No limitation of liability found — check.
- Renewal found but no notice period — check how renewal is stopped.

## Also found (not risk-scored)

Affiliate License-Licensor, Agreement Date, Document Name, Effective Date, Expiration Date, Governing Law, License Grant, Parties, Post-Termination Services

---
*Triage aid, not legal advice. Scores come from the team's risk-factor table (`docs/risk_factors.md`). "Not found" can mean the model missed a clause.*
