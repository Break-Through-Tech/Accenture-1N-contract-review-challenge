# Rule recalibration (plan: docs/rule_recalibration_plan.md)

**Never paste anything from this folder into a model.** It holds what the prompts hide.

| File | What it is |
|---|---|
| `tune_key.csv` | For each tune sheet row: contract, v1 rule score, whether a rule signal fired, and which rows are repeats |
| `overlap_key.csv` | For each overlap row: the #36 clause it came from (`old_clause_id`), contract, v1 rule score |
| `tune/`, `overlap/` | Written by `rule_recalibration.py agreement`: agreement between models, self-consistency on repeats, consensus (median) |
| `proposed_rules_v2.json` | Written by `rule_recalibration.py apply`: proposed weights and the keep/drop decision for the text signals. Written into `risk_rules.py` as rules v2 after it runs |

## Results (2026-12-05)

**All reference scores here are AI judgments, from three models (A, B, C) whose names and versions weren't
recorded.** A and C gave identical scores on 93% of tune clauses, so they may be the same model or close
relatives; the consensus may effectively rest on two independent readings, not three.

**Agreement between the models** (`tune/agreement.json`, `overlap/agreement.json`): mean pairwise Spearman
0.93 on tune and 0.97 on overlap; every model scored all 8 repeated clauses identically.

**Rules v2** (`proposed_rules_v2.json`, applied to `notebooks/risk_rules.py`): five weights moved down
(Uncapped Liability 5→3, Change Of Control 4→3, Non-Compete 4→3, Termination For Convenience 3→2,
Renewal Term 3→2). Text signals kept: with signals minus weight-only was −0.08 (−0.23 to +0.08), and the
pre-registered rule drops them only if the whole interval favours weight-only.

**One evaluation on validation** (`evaluation_validation.json`; 95% intervals resample contracts):

| Reference | Version | Spearman | Weighted kappa | Mean score (reference) |
|---|---|---|---|---|
| #36 files, 76 clauses | v1 | 0.27 (0.03–0.52) | 0.28 (0.06–0.49) | 3.11 (2.63) |
| | v2 | 0.28 (0.06–0.51) | 0.31 (0.10–0.51) | 2.71 (2.63) |
| AI consensus, 26 overlap clauses | v1 | 0.43 (0.02–0.73) | 0.35 (0.02–0.64) | 3.15 (2.35) |
| | v2 | 0.45 (0.05–0.73) | 0.42 (0.07–0.66) | 2.81 (2.35) |

- **v2 fixes the level, not the ranking.** Scores move toward the references (mean 3.11 → 2.71 against 2.63),
  so kappa rises a little, but the ranking barely changes: v2 minus v1 Spearman is +0.01 (−0.08 to +0.11)
  on #36 and +0.02 (−0.12 to +0.17) on the overlap. Ranking within a category depends on the text signals,
  which v2 didn't change.
- **The #36 files and blind AI models agree closely** on the 26 overlap clauses (Spearman 0.79). That fits the
  earlier suspicion that the #36 files are AI-written, or simply that the clauses are read consistently.
- **The review queue gets smaller.** On validation gold spans, Review first falls from 17 to 11 contracts and
  Low rises from 4 to 8. On train + tune gold, Review first falls from 69 to 27 of 326.
- **The length confound remains:** risk points vs number of clause types found, Spearman 0.84 → 0.80.

Per the plan, nothing is changed after this evaluation.

## Outputs regenerated with rules v2

`results/risk_rules/`, `results/contract_scoring/` (including `label_free_checks.json`),
`results/triage_pipeline/validation/` and `results/clause_confidence/` were rerun with the v2 weights, and
the numbers quoted in `docs/contract_scoring.md` and `docs/november_review.md` updated. The demo computes
its data when it starts, so it uses v2 automatically. `results/rule_validation/` (#37) and
`results/risk_validation/` (#36) stay as they are: they document v1.

Nothing else was re-tuned after the weights changed:
- **Review-first cut-off (8 points):** now puts 8% of train + tune contracts in Review first, not a fifth.
  It wasn't moved to restore a target share.
- **Unconfirmed-clause policy:** still base weight. Under v2 the tune comparison favours scoring the fallback
  text by a small margin (Spearman 0.905 vs 0.899) on only 6 gold Review-first contracts.
- **Validation:** the model's queue now matches the gold queue for 66 of 82 contracts (70 with v1). It's
  reported, not acted on.
