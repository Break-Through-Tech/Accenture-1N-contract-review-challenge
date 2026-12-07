# Retraining the classifier ourselves (deviation, before the test set is opened)

**Written and committed on 2026-12-06, before any retraining.** The fine-tuned weights behind every result so
far (`modernbert_v2_biasinit` and `modernbert_v1_6ep`) live only in a teammate's Google Drive, and the team
decided to retrain both runs rather than wait for them. A retrained model gives slightly different
probabilities (GPU training isn't bit-for-bit reproducible), so everything fitted to the old probabilities is
**refitted mechanically, with the rules already decided**. Nothing is re-decided, and the CUAD test set stays
closed until the end.

## 1. Retrain (exactly the saved settings)

`notebooks/modernbert_finetune.py`, same code and data, settings from each run's `run_config.json`:

| Run | Options |
|---|---|
| `modernbert_v2_biasinit` | `--bias-init`, 3 epochs |
| `modernbert_v1_6ep` | plain, `--epochs 6` |

Both: `answerdotai/ModernBERT-base`, max length 768, learning rate 5e-5, batch 8 × 2 accumulation, weight decay
0.01, seed 0, best checkpoint by tune macro AP (the script's default). Precision follows the GPU as the script
decides it: bf16 on an L4 or A100 (as originally, on an A100), fp16 on a T4; the run records which. The new tune and validation
probabilities replace the files in `results/<run>/`; the old ones stay in git history (commit `c3dec49`).

**Sanity check, not a choice:** the retrained ensemble's chunk-level tune macro AP should be within 0.03 of the
original's (0.590). If it isn't, training went wrong: stop and investigate the run, don't tune anything.

### Attempt 1 lost (2026-12-06), recorded before attempt 2

Both runs trained to completion on a Colab T4 (fp16, transformers 5.24.0, torch 2.14.1), writing straight into
Google Drive. The runtime disconnected before Drive finished uploading, and every file except each model's
`config.json` was lost; no probabilities were saved. What the runs printed (chunk level):

| Run | Best checkpoint | Tune macro AP | Tune micro AP | Val macro AP |
|---|---|---|---|---|
| `modernbert_v2_biasinit` | epoch 3 | 0.572 (original 0.569) | 0.748 (0.753) | 0.577 (0.570) |
| `modernbert_v1_6ep` | epoch 5 | 0.595 (original 0.557) | 0.747 (0.730) | 0.564 (0.527) |

Attempt 2 repeats both runs with the same command, writing to the Colab disk first and copying to Drive at the
end. **Attempt 2's models are used whatever they score;** the two attempts are not compared to pick one.

## 2. Refit, with the rules as decided (`notebooks/refit_after_retrain.py`)

All on the 66 tune contracts, using the retrained ensemble (mean of the two runs):

| What | Rule (unchanged) | Column in `results/error_analysis/selected_thresholds.csv` |
|---|---|---|
| Evidence cut-offs | per category, best chunk-level F1 on the 0.01–0.95 grid (0.5 if no tune positives), as in `error_analysis.ipynb` | `threshold_ensemble_top2_chunk_f1` |
| Round-1 cut-offs | contract-level best F1; fewer than 3 positive contracts → median of the others | `threshold_ensemble_top2_round1` |
| Flag cut-offs | round-2: contract-level best F2 for the 13 risk-scored categories; round-1 values for the others and for Cap On Liability | `threshold_ensemble_top2` |

The script is checked first by reproducing the current file from the **old** saved probabilities.

Then, as before: regenerate the outputs (`evidence_span_extraction`, `triage_pipeline --all-val`,
`clause_confidence`, `contract_level_checks`, `contract_level_eval`) and re-measure the confidence rates on
tune.

## 3. Kept as decided (not revisited)

Rules v2 weights and signals; the unconfirmed-clause policy (base weight); dropping the renewal-notice flag from
model output; no TF-IDF blend; the choice of cut-off rules themselves; the test plan and its deviations.

## 4. Then

One validation report of the retrained pipeline (reported only), freeze, record the commit, push, and run
`notebooks/test_run.py` (predict with the retrained weights, then evaluate) once.
