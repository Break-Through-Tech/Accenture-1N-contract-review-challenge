# Contract triage report: GOCALLINC\_03\_30\_2000-EX-10.7-Promotion Agreement

- **Review priority: Low** (rank 80 of 82). 0 risk points, no High clause and no missing protection.
- **Risk points: 0** from 1 risk clause type found (0 High, 0 Medium).
- Clauses from: ModernBERT ensemble_top2 predictions with regex evidence sentences (saved, issue #32).
- Confidence = how often a clause like this (confirmed by its wording or not, model probability above or below 0.5) was really in the contract, on the tune contracts. Unconfirmed clauses show no evidence.

## Flagged clauses

| Category | Bucket | Score | Confidence | Why | Evidence |
|---|---|---|---|---|---|
| Audit Rights | Low | 2 | Medium (85%)<br>model 0.92 | Unconfirmed: flagged by the model, but no wording typical of this clause was found in the flagged passage, so nothing could be read and the score is the base weight. | None found: read the flagged passage, near “8. Representation and Warranties -----------------------------”, about 36% through the contract. |

## Liability cap

- Flagged by the model, but no cap wording was found in the flagged passage — check.
- Confidence: Medium (85%), model 0.76
- Evidence: None found: read the flagged passage, near “9. Indemnity ---------”, about 43% through the contract.

## Missing protections

- None.

## Also found (not risk-scored)

Expiration Date, Governing Law, Minimum Commitment, Parties, Revenue/Profit Sharing, Volume Restriction

---
*Triage aid, not legal advice. Scores come from the team's risk-factor table (`docs/risk_factors.md`). "Not found" can mean the model missed a clause.*
