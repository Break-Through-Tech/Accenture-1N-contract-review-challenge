# Risk bucket thresholds (issue #34)

Risk rules assign each found clause a score from 1 to 5. The selected cutoffs are **Low: 1–2, Medium: 3, High: 4–5**. `Cap On Liability` is protective and flag-only (score 0); missing-clause flags are not bucketed.

## Gold-score comparison

The analysis scores one joined clause per contract/category from gold CUAD answer spans, using the internal 260-contract train split. Spans are cleaned exactly like the contract text the model and rules see (`risk_validation_set.load_gold_spans`, as in #36, #37 and #39); an earlier version read the raw answer text, which scored 13 train clauses differently and moved 6 of them to another bucket, without changing the cutoffs. It does not use model predictions or probabilities. The plotted score distribution is `results/risk_rules/score_distribution.png`.

| Gold score | Train clauses | Share |
|---:|---:|---:|
| 1 | 158 | 15.3% |
| 2 | 271 | 26.2% |
| 3 | 196 | 18.9% |
| 4 | 286 | 27.6% |
| 5 | 124 | 12.0% |

Two cutoff strategies were compared. The nearest-thirds method exhaustively tests boundaries between observed integer scores, keeps tied scores together, and minimizes the sum of squared deviations from equal bucket sizes. If partitions tie, it prefers cutoffs closest to the semantic 2/3 boundaries, then the lower boundaries.

| Method | Cutoffs (Low / Medium / High) | Train bucket counts (share) |
|---|---|---|
| Score-meaning bands | 1–2 / 3 / 4–5 | 429 (41.4%) / 196 (18.9%) / 410 (39.6%) |
| Nearest thirds | 1–2 / 3 / 4–5 | 429 (41.4%) / 196 (18.9%) / 410 (39.6%) |

Because scores have only five discrete values, the closest available split is not equal thirds: moving the 3-score group would make the overall sizes less balanced. The distribution-based and score-meaning methods select the same boundaries, so the semantic bands are retained: they are straightforward to explain and preserve the score scale's meaning.

Applied unchanged as descriptive checks, those cutoffs put tune (66 contracts) at 108 / 55 / 104 clauses (40.4% / 20.6% / 39.0%) and validation (82 contracts) at 132 / 65 / 121 (41.5% / 20.4% / 38.1%). In train, the three buckets include 9, 11, and 10 of the 13 scored categories; in tune, 8, 11, and 9; in validation, 7, 10, and 9. These are distribution and category-coverage checks only. CUAD has no legal-risk labels, so this comparison cannot establish legal accuracy or correctness.

## Gold clause examples

These are examples of the rules' outputs, not legal conclusions.

**Low**

- **2 — Anti-Assignment**, Aduro Biotech consulting agreement: “This Agreement shall not be assignable by Consultant.”
- **2 — Insurance**, Leclanché joint development and marketing agreement: “Oak Ridge shall arrange product liability and warranty insurance.”
- **1 — Termination for Convenience**, Biocept collaboration agreement: “Both parties shall have the right to terminate this Agreement at any time, for any or for no reason, upon one hundred twenty (120) days written notice to the other party.”

**Medium**

- **3 — Renewal Term**, Bravatek reseller agreement: “Contract is renewable for 1 year extension by amendment to this agreement.”
- **3 — Termination for Convenience**, Principal Life broker-dealer marketing and servicing agreement: “Any Party hereto may terminate this Agreement at any time upon prior written notice.”
- **3 — Insurance**, Medalist Diversified REIT consulting agreement: “In this regard CONSULTANT shall be an additional insured under Company's applicable insurance coverages”

**High**

- **4 — Renewal Term**, Ferroglobe outsourcing agreement: “It is established by calendar year and renewed tacitly every year.”
- **4 — Exclusivity**, drkoop.com sponsorship agreement: “The Vitamin Shoppe is the proud exclusive vitamin sponsor of drkoop.com.”
- **5 — Non-Compete**, Kallo strategic alliance agreement: “Agent may not offer or promote competitive products without the consent of Kallo.”

## Reproducing the comparison

Run `python notebooks/risk_bucket_analysis.py` from the repository root. It reads gold answers directly from `data/cuad/train_separate_questions.json`, validates answer offsets, and writes the score distribution, cutoff comparison, example clauses, and plot under `results/risk_rules/`. Train selects the thresholds; tune and validation are not used to fit them.
