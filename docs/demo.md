# Contract risk review demo (issue #46)

A Streamlit app that walks through one contract end to end: the clauses the model found, the evidence
highlighted in the contract, a rule-based risk score with its reasons, and "Not found — check" flags. A
second tab ranks all 82 validation contracts by which to open first.

It uses saved model output only, so it runs on a laptop with **no GPU and no model weights**.

## Run it

From the repository root, in a **Python 3.11 or 3.12** environment. `requirements.txt` pins NumPy below 2, and
NumPy 1.26 has no ready-made packages for Python 3.13+, so `pip install` fails there while trying to compile it.
Check with `python --version`. If you have a newer Python, make a 3.11 environment first, e.g.
`uv venv .venv --python 3.11` and then `uv pip install --python .venv/Scripts/python.exe ...` instead of `pip install ...`.

```bash
pip install -r requirements.txt          # or, for the demo alone: pip install "numpy<2" pandas scipy "pyarrow<23" streamlit
streamlit run notebooks/demo_app.py
```

It opens at http://localhost:8501. The first load takes a few seconds: it reads `data/cuad/train_separate_questions.json`
and runs the risk rules on every validation contract. After that it's cached.

`pyarrow` has to stay below 23 while `requirements.txt` pins NumPy below 2 (pyarrow 23+ needs NumPy 2, and
Streamlit imports pyarrow).

## What it reads

| Input | From |
|---|---|
| Clauses found + evidence sentences + offsets | `results/evidence_span_extraction/regex/predictions.csv` (#32): ModernBERT `ensemble_top2` with tune-picked cutoffs |
| Risk scores, reasons, flags | `notebooks/risk_rules.py` (#33) |
| Confidence per clause; unconfirmed clauses | `notebooks/clause_confidence.py` (rates measured on tune, see `docs/contract_scoring.md`) |
| Review priority and queue order | `notebooks/contract_scoring.py` (#39) |
| Contract text, CUAD expert labels | `data/cuad/train_separate_questions.json`, cleaned with `cuad_cleaning` as in training |

Only the 82 validation contracts (`data/splits/val_contracts.txt`) are shown. `test.json` is never read.

## Walking through it in a presentation

1. **Review queue tab:** "Out of 82 contracts, these are the ones to open first."
2. Pick a contract near the top. **Contract report:** priority and risk points, then the 4–5 clauses open
   with their confidence, reasons and the evidence highlighted in context. Clauses marked "unconfirmed" were
   flagged without any wording typical of them, so they show no evidence. They say where they were flagged
   (nearest heading and position) and show that passage without highlighting.
3. Turn on **Compare with CUAD expert labels** to show honestly what the model found, missed or flagged by mistake.
4. **How it works tab:** pipeline, baseline vs. ModernBERT numbers, limitations.

## Still to connect

- **Low/Medium/High buckets:** they come from #34.
- **Live scoring of a new contract:** needs `predict.py` (#31) and the model weights on Google Drive. The #40
  pipeline is the natural place to plug it in.

## Tests

```bash
python -m unittest discover -s notebooks -p "test_demo_app.py"
```

The tests include a headless run of the app over all 82 contracts (skipped if streamlit isn't installed).
