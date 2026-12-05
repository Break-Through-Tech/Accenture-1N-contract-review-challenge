# Analysis plan for the outside AI's scores (written 2026-12-04, before any scores were seen)

Data: 72 tune clauses (+8 repeats) in clauses.csv; private key in key.csv (contract, category, rule score,
whether a rule signal fired). The AI saw only id, category and clause text.

1. **Validity checks:**
   - all 80 ids present once, scores whole numbers 1–5;
   - self-consistency on the 8 repeats (exact match, mean absolute difference);
   - if a second fresh run is pasted, run-to-run Spearman and weighted kappa.
2. **Rules vs AI on the 72 clauses:**
   - Spearman and quadratic-weighted kappa, with 95% intervals resampling contracts (2,000 reps, seed 0);
   - bucket counts (High/Medium/Low) for each.
3. **Weight-only vs full rules against the AI:** paired contract-bootstrap interval of the difference.
4. **Per category:** AI mean vs table weight, and rule mean minus AI mean, with n.
5. **Do signals point the AI's way?** Within each category, compare the AI's mean on clauses where a rule
   signal fired upward vs downward vs none.
6. **Construct check:** AI score distribution for Uncapped Liability and Renewal Term. Expectation, written
   now: lower than the rules' 5 and 4.
7. **"favours":** share one-sided vs mutual, and the AI's mean score for each.

Reporting only. No weight, signal or cutoff changes from these results without a team decision
(docs/rule_recalibration_plan.md). The scores are an AI reference, labelled as such everywhere.
