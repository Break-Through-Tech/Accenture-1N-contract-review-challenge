# End-to-end triage pipeline (issue #40)

One command turns a raw contract into a triage report. Code: `notebooks/triage_pipeline.py`.

```
raw text ─► clean + chunk ─► ModernBERT ─► evidence sentences ─► clause risk ─► contract priority + report
            cuad_cleaning     predict      evidence_span_        risk_rules     contract_scoring
            chunking_util     (#31)        extraction (#32)      (#33, #34)     (#39)
```

Every stage is imported from the module that owns it, so the pipeline can't drift from training the way
the notebook's hand-built chunker once did. Between stages it checks, and stops with an error if:

- any chunk is longer than 768 model tokens (`chunking_util.check_no_truncation`);
- any chunk is missing a score for one of the 41 categories, or has a probability outside [0, 1];
- any evidence span lies outside the contract text, or the text at its offsets differs from the evidence;
- in saved mode, the saved chunk ids differ from re-chunking the contract (meaning the chunker changed).

## Run it

From the repository root (or from `notebooks/`; paths are resolved from the file, so either works):

```bash
# A validation contract, from the saved model probabilities: no weights, no GPU, ~20 s on a laptop
python notebooks/triage_pipeline.py --contract-id "ABILITYINC_06_15_2020-EX-4.25-SERVICES AGREEMENT"

# Any contract as a UTF-8 text file, with the real model
python notebooks/triage_pipeline.py --text-file my_contract.txt --model-root /path/to/cuad_finetune/runs

# All 82 validation contracts (saved mode, ~2 min): run log, review queue, gold-vs-model comparison (#38)
python notebooks/triage_pipeline.py --all-val
```

`--all-val` writes `results/triage_pipeline/validation/`. That includes `run_log.csv`, one row per
contract with its size, chunk count, largest chunk in tokens, categories found and run time, plus
whether its evidence matches #32's saved predictions and any error. A failing contract is logged and
the others still run, and the command exits with an error at the end if any failed.

Output goes to `results/triage_pipeline/<contract>/`:

| File | Contents |
|---|---|
| `report.md` | The triage report: priority, risk points, flagged clauses with reasons and evidence, liability cap, missing protections |
| `clauses.csv` | One row per risk clause type: score, bucket, reasons, evidence |
| `evidence.csv` | Every flagged category with its evidence sentence, character offsets and model probability |

From Python: `triage_pipeline.run_contract(raw_text, contract_id, mode="saved" | "live")` returns every
intermediate table plus the report.

### Saved mode vs live mode

- **Saved** (`--contract-id`, the default for validation contracts) reads `results/<run>/val_probs.parquet`
  for the two ensemble runs. It only covers the 82 validation contracts, and refuses any other contract.
  Its evidence matches #32's `results/evidence_span_extraction/regex/predictions.csv` row for row (tested).
- **Live** (`--text-file`, or `--contract-id ... --live`) runs `predict.predict_contract`, so it needs
  the weights.

## Getting the model weights (live mode)

The weights aren't in the repo. They're in Albert's Google Drive under `cuad_finetune/runs/`, one folder
per run with `model/config.json` and `model/model.safetensors`. The ensemble needs
`modernbert_v2_biasinit` and `modernbert_v1_6ep`. Ask Albert for access. If the folder was shared with you,
add a shortcut to it in My Drive so Colab can see it.

`predict.py` looks for the model folder in this order: `--model-root`, the `CUAD_MODEL_ROOT` environment
variable, then `/content/drive/MyDrive/cuad_finetune/runs` (Colab with Drive mounted).

### Colab

```python
from google.colab import drive
drive.mount("/content/drive")
!git clone https://github.com/Break-Through-Tech/Accenture-1N-contract-review-challenge.git /content/repo
!pip install -q git+https://github.com/brandonstarxel/chunking_evaluation.git backoff
%cd /content/repo/notebooks
!python triage_pipeline.py --text-file /content/my_contract.txt
```

Colab's preinstalled torch and transformers work, and the model root is found automatically once Drive
is mounted.

### Local

Install `requirements.txt`, download the two run folders, then pass `--model-root` or set `CUAD_MODEL_ROOT`.

**Intel Mac:** torch 2.2 is the last release with Intel-Mac wheels, and transformers 5.x refuses to load
models with torch below 2.6. It prints "PyTorch was not found" and live mode fails. Saved mode is
unaffected. `requirements.txt` now installs transformers 4.49.0 on Intel Macs only. An environment set up
before that change still has 5.x; fix it with:

```bash
pip install "torch==2.2.2" "transformers==4.49.0" "numpy<2"
```

That combination was checked end to end with stand-in weights (a randomly initialised ModernBERT with the
41 CUAD labels). It confirms the plumbing, not the predictions. Apple-silicon Macs, Windows and Linux can
use current torch and transformers.

## Limits

- Live mode hasn't been run here with the real weights, which weren't available. The saved-mode check
  covers everything after the model, and `predict_check.py` (#31) already checked that the weights
  reproduce the saved probabilities.
- Evidence is sentence-level. A clause whose only evidence is #32's fallback sentence is "unconfirmed": it
  isn't scored from that sentence or shown, its confidence is lower, and the report points to where it was
  flagged instead (see `docs/contract_scoring.md`).
