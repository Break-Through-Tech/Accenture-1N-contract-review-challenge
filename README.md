# Accenture Contract Review Challenge

A contract triage tool built on the CUAD dataset: it finds the clauses that matter in a contract, scores their risk with written reasons, and tells a reviewer which contracts to open first.

---

### 👥 **Team Members**

| Name           | GitHub Handle    | Contribution |
| -------------- | ---------------- | ------------ |
| Albert Yorn    | @albrtyrn        | Sized chunks with the ModernBERT tokenizer, fine-tuned ModernBERT and ran the class-imbalance experiments, built the inference pipeline (`predict.py`) |
| Josiah De Leon | @josweon         | Data schema docs, ModernBERT training smoke test, targeted improvement experiments, evidence span extraction, risk bucket thresholds |
| Alec Borque    | @AlecDerinBorque | Data loading, cleaning, EDA and chunking; error analysis and threshold tuning; risk rules engine, contract triage score, end-to-end pipeline, rule validation and the November review |
| Dunni DK       | @Dunni14         | Per-category threshold tuning for the TF-IDF baseline, the risk-factor table behind the risk layer, environment fixes, README results |
| Isabella W     | @isa9955         | Team risk validation set (sample, annotation guide, agreement analysis) and the Streamlit demo |
| Arielle M.     | @ariellemak      | EDA visualizations and the Phase 7B error analysis |

---

## 🎯 **Project Highlights**

* Fine-tuned **ModernBERT-base** to detect all **41 CUAD clause types** in long commercial contracts. Our final ensemble reaches **0.59 macro AP** on validation, against **0.41** for a TF-IDF + logistic regression baseline.
* Found that **bias initialization** (starting each category's output at its real positive rate) was the biggest single gain: **+0.11 macro AP** over plain fine-tuning, and more than training twice as long gave.
* Built an **end-to-end triage pipeline** that turns a raw contract into a ranked review list with a clause-level risk score, the evidence sentence and the reason behind every flag. It ran on all 82 validation contracts in 0.3 to 8 seconds each without a GPU.
* Kept the evaluation **leak-free**: every model, cutoff and rule was chosen on train or tune contracts, and the 102-contract test set is untouched.

---

## 👩🏽‍💻 **Setup and Installation**

**1. Clone the repository**

```bash
git clone https://github.com/Break-Through-Tech/Accenture-1N-contract-review-challenge.git
cd Accenture-1N-contract-review-challenge
```

**2. Create a Python 3.11 or 3.12 environment and install dependencies**

`requirements.txt` pins NumPy below 2, which has no ready-made packages for Python 3.13+.

```bash
python3.11 -m venv .venv          # Windows: py -3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**3. Data**

CUAD v1 is already in [`data/cuad/`](data/cuad/README.md), so there's nothing to download. The contract-level splits are in [`data/splits/`](data/splits) (260 train / 66 tune / 82 validation contracts). The processed chunks in `data/processed/` aren't committed: run [`notebooks/main_pipeline.ipynb`](notebooks/main_pipeline.ipynb) to rebuild them if you want to retrain.

**4. Run it**

No GPU or model weights are needed for the 82 validation contracts, because they run from saved model output.

```bash
# Interactive demo: one contract end to end, plus the ranked review queue
streamlit run notebooks/demo_app.py

# Triage report for one validation contract
python notebooks/triage_pipeline.py --contract-id "ABILITYINC_06_15_2020-EX-4.25-SERVICES AGREEMENT"

# All 82 validation contracts
python notebooks/triage_pipeline.py --all-val

# Tests
python -m unittest discover -s notebooks -p "test_*.py"
```

New contracts (`--text-file`) need the fine-tuned weights, which aren't in the repo. See [`docs/triage_pipeline.md`](docs/triage_pipeline.md) for where to get them and how to run on Colab. Training runs on a Colab GPU with [`notebooks/modernbert_finetune_colab.ipynb`](notebooks/modernbert_finetune_colab.ipynb).

---

## 🏗️ **Project Overview**

This project is part of the **Break Through Tech AI Program**, completed in partnership with **Accenture**.

Legal and procurement teams review thousands of contracts to find the few clauses that carry real risk, such as uncapped liability, non-competes or automatic renewals. A reviewer facing hundreds of contracts can't give every page equal attention, and one missed clause can be expensive. Our goal was an **auditable triage tool**: one that doesn't replace a lawyer, but tells the reviewer where to look first and why.

Using the **Contract Understanding Atticus Dataset (CUAD)**, the pipeline:

1. **Cleans and chunks** each contract into pieces the model can read.
2. **Detects clauses** with a fine-tuned ModernBERT classifier (41 clause types).
3. **Picks the evidence sentence** behind each flag.
4. **Scores each clause's risk** from 1 to 5 with rules built from our risk-factor table, and buckets it Low, Medium or High.
5. **Ranks the contract** as Review first, Normal or Low, and writes a report a reviewer can check.

---

## 📊 **Data Exploration**

CUAD v1 has **510 commercial contracts** annotated by legal experts for **41 clause categories**, stored as SQuAD-style JSON with character offsets for each clause ([`data/cuad/DATA_GUIDE.md`](data/cuad/DATA_GUIDE.md)).

**What we found**

* **Severe class imbalance.** Only **2.37%** of (chunk, category) pairs are positive, and **10 categories** have fewer than 50 training positives. Predicting "no clause" everywhere would be 97.6% accurate, so we chose models by **average precision (AP)** and report F1, not accuracy.
* **Contracts are long and vary widely.** Validation contracts alone run from about 1,000 to 233,000 characters (1 to 104 chunks), far beyond what a model reads in one pass.
* **Some labels look loose or inconsistent.** Error analysis found "false positives" that contain explicit clause wording, which points to missing or uneven gold labels in places.

**How we prepared it**

* **Offset-preserving cleaning:** removed extra whitespace and page-number boilerplate while keeping a character map, so every CUAD answer span still lines up with the cleaned text.
* **Tokenizer-aligned chunking:** split contracts with ModernBERT's own tokenizer into 750-token windows with a 187-token overlap (768 tokens max input). **99.7%** of labeled clauses stay intact inside a chunk. An earlier version sized chunks with a different tokenizer and let some run past the model's limit, so we rebuilt it and added a truncation check.
* **Leak-free splits:** split at the **contract level** (260 train / 66 tune / 82 validation from the official training set), so no contract appears in two splits. The official 102-contract test set is kept for one final evaluation.

EDA notebooks: [`notebooks/eda.ipynb`](notebooks/eda.ipynb), [`notebooks/eda2.ipynb`](notebooks/eda2.ipynb) and [`notebooks/main_pipeline.ipynb`](notebooks/main_pipeline.ipynb).

---

## 🧠 **Model Development**

**Baseline.** TF-IDF features with one logistic regression per category, with per-category cutoffs tuned on the tune contracts.

**Transformer.** We fine-tuned [`answerdotai/ModernBERT-base`](https://huggingface.co/answerdotai/ModernBERT-base) as a multi-label classifier with 41 independent sigmoid outputs, one per category, on chunk-level labels. All runs share the same data, code and settings (learning rate 5e-5, effective batch 16, 3 epochs, seed 0, A100 GPU) and change one thing at a time ([`results/README.md`](results/README.md)):

| Run | What changed | Validation macro AP |
|---|---|---|
| v1 | Nothing (plain fine-tuning) | 0.478 |
| **v2** | **Bias initialization** | **0.584** |
| v3 | Class weights, √(negatives ÷ positives) | 0.547 |
| v4 | Oversample chunks from the 10 rarest categories 3× | 0.540 |
| v1, 6 epochs | Twice the training | 0.540 |

* **Model choice:** the final model is an ensemble that averages the probabilities of v2 and the 6-epoch v1. Each category gets its own cutoff, picked to maximize F1 on the tune contracts.
* **What didn't help** ([`results/improvement_experiments/README.md`](results/improvement_experiments/README.md)): a lower learning rate (3e-5) hurt, a threshold floor for rare categories didn't pass cross-validation on tune, and adding class weights on top of bias init tied v2 overall.

![Per-category F1, TF-IDF baseline vs the ModernBERT ensemble](results/error_analysis/baseline_vs_transformer_f1.png)

**Risk layer.** On top of the classifier:

* **Risk-factor table** ([`docs/risk_factors.md`](docs/risk_factors.md)): 13 clause types get a weight from 2 to 5 and the wording that makes them riskier or safer, drawn from public legal guides.
* **Rules engine** ([`notebooks/risk_rules.py`](notebooks/risk_rules.py)): starts each found clause at its weight, moves it up or down by at most 2 based on its wording, and lists every reason. Scores 1–2 are Low, 3 is Medium, 4–5 is High ([`docs/risk_bucket_thresholds.md`](docs/risk_bucket_thresholds.md)).
* **Contract triage** ([`docs/contract_scoring.md`](docs/contract_scoring.md)): sums clause scores into risk points and assigns Review first (8+ points), Low (at most 1 point, no High clause, no missing protection) or Normal.
* **Validation:** the team hand-scored 76 validation clauses to check the rules against ([`results/rule_validation/README.md`](results/rule_validation/README.md)).

---

## 📈 **Results & Key Findings**

All numbers are on the 82 **validation** contracts. Every choice (model, cutoffs, rules, scoring method) was made on the 260 train or 66 tune contracts, and the 102-contract `test.json` set hasn't been touched. Full write-up: [`docs/november_review.md`](docs/november_review.md).

### 1. Finding clauses

Chunk-level scores with per-category best-F1 cutoffs picked on tune ([`results/error_analysis/experiment_log.csv`](results/error_analysis/experiment_log.csv)):

| Model | Macro AP | Macro F1 | Micro F1 | Precision | Recall |
|---|---|---|---|---|---|
| TF-IDF + logistic regression baseline | 0.41 | 0.37 | 0.43 | 0.39 | 0.49 |
| ModernBERT v2 (bias init) | 0.58 | 0.54 | 0.64 | 0.59 | 0.69 |
| **Final ensemble (v2 + v1 6-epoch)** | **0.59** | **0.56** | **0.66** | **0.63** | **0.70** |

* **Bias initialization was the biggest single gain:** +0.11 macro AP over plain fine-tuning (95% CI +0.08 to +0.14, resampling contracts), and it beat the plain model trained for twice as long ([`results/README.md`](results/README.md)).
* **The ensemble beats the baseline on every measure.** Averaging v2 with the 6-epoch run lifts precision to 0.63 while holding recall at 0.70.
* **Common clauses are strong, rare ones aren't solved.** Governing Law, Insurance, Expiration Date, Parties and Audit Rights reach validation AP 0.92 to 0.96. Price Restrictions, Non-Disparagement, Source Code Escrow, Most Favored Nation and Competitive Restriction Exception still score F1 0 at a 0.5 cutoff.

### 2. Finding the evidence

* The sentence picker (#32) covers **51% of gold answer spans**, and 33% of its evidence rows overlap a gold span.
* For 28% of rows no category wording was found. On tune, the clause was really there 96% of the time when wording was found, but only 56% of the time without it. Those clauses are now marked **unconfirmed**: the fallback sentence isn't scored, so they count at their category's base weight.
* Every clause carries a confidence level measured on tune: High (really there 97% of the time), Medium (81 to 85%) or Low (42%).

### 3. Scoring risk

Rules vs the 76 hand-scored validation clauses from 49 contracts ([`results/rule_validation/README.md`](results/rule_validation/README.md)):

| | Spearman | Weighted kappa | Exact bucket match |
|---|---|---|---|
| Annotator vs annotator (ceiling) | 0.87 | 0.74 | 58% |
| **Rules vs consensus** | **0.27** (95% CI 0.03 to 0.52) | **0.28** (0.06 to 0.49) | 41% |

* **The rules agree weakly and over-rate.** They call 33 clauses High where the hand scores call 16 High. Most of the gap comes from four categories: Uncapped Liability, Renewal Term, IP Ownership Assignment and Exclusivity.
* **Why:** the category weight sets most scores (41 of 76 clauses end exactly at it). The weights describe how bad a category *can* be, while annotators scored the clause in front of them.
* **What doesn't help:** shifting the Medium/High cutoffs by 10 to 20% changes little, and dropping the text signals gives a statistically indistinguishable result. On clauses the model finds, scoring from the model's evidence agrees as well as scoring from gold spans, so the weakness is in the rules, not the classifier.
* **Caveat:** the origin of the three annotation files wasn't verified, and their scores closely track an AI-written reference file. Treat them as an unverified, possibly LLM-assisted reference, not proven human judgment.

### 4. End-to-end triage

`python notebooks/triage_pipeline.py --all-val` ([`docs/triage_pipeline.md`](docs/triage_pipeline.md)):

* **All 82 contracts ran cleanly** from raw text to a ranked review list, at 0.3 to 8 s each without a GPU.
* **Review queue:** 16 Review first, 63 Normal, 3 Low.
* **Triage holds up to classifier errors.** Against the same triage run on gold labels, risk points correlate 0.77 (Spearman), 70 of 82 contracts get the same priority, and the model puts 13 of the 17 gold Review-first contracts in Review first.
* **Bugs found and fixed:** 8 contracts crashed contract scoring when no risk clause was found, and two negation errors ("except by operation of law", "shall not be deemed a penalty") were scored as riskier.
* **Every flag is auditable:** each report lists the clause, its bucket and score, the reasons quoted from the text, the model probability and an evidence snippet. Samples are in `results/triage_pipeline/validation/sample/` and `results/contract_scoring/sample_reports/`, and the Streamlit demo is in [`docs/demo.md`](docs/demo.md).

---

## 🚀 **Next Steps**

**Limitations**

* **Not legal advice.** Risk scores are checked against unverified team annotation files, not a legal expert, and nobody on the team is a lawyer. The tool is for triage.
* **The risk rules over-rate** four categories and agree only weakly with the hand scores (section 3).
* **Single training seed.** Every model was trained once with seed 0, so the intervals cover which contracts are in validation, not training randomness.
* **Missed clauses.** Recall is 0.70, and 19 of the 76 hand-scored clauses weren't found at all, so a "Not found" flag often means the model missed it.
* **Priority partly tracks contract length.** Risk points are summed, so they correlate 0.59 with length and 0.84 with the number of clause types found.
* **Untested on unseen contracts.** Live mode hasn't been run with the real weights, and `test.json` is untouched.

**With more time**

1. **Confirm where the #36 annotations came from,** then collect blind human annotations on tune contracts so validation stays clean ([`docs/rule_recalibration_plan.md`](docs/rule_recalibration_plan.md)).
2. **Recalibrate the four over-rated weights on tune** with pre-registered rules, freeze rules v2, and evaluate once on validation.
3. **Crash-test 2 to 3 unseen contracts** with the real weights, without opening the reports.
4. **Run the single frozen evaluation on `test.json`.**
5. **Train a second seed** to confirm the smaller model gaps, and replace the regex evidence picker with a trained span extractor.

---

## 📝 **License**

The project's own license hasn't been chosen yet; it needs our Challenge Advisor's approval.

The CUAD data in `data/cuad/` is © The Atticus Project and licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Work built on it should credit The Atticus Project and cite the CUAD paper.

---

## 📄 **References**

* Hendrycks, D., Burns, C., Chen, A., & Ball, S. (2021). *CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review.* NeurIPS Datasets and Benchmarks Track. [Dataset page](https://www.atticusprojectai.org/cuad/) · [GitHub](https://github.com/TheAtticusProject/cuad)
* Warner, B., et al. (2024). *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference* (ModernBERT). [Model card](https://huggingface.co/answerdotai/ModernBERT-base)
* [Hugging Face Transformers](https://github.com/huggingface/transformers), [PyTorch](https://pytorch.org/), [scikit-learn](https://scikit-learn.org/) and [chunking_evaluation](https://github.com/brandonstarxel/chunking_evaluation).
* The public legal guides behind each risk weight and signal are listed per category in [`docs/risk_factors.md`](docs/risk_factors.md).

---

## 🙏 **Acknowledgements**

Thank you to **Hetal Jetani** (Accenture), our Challenge Advisor, and **Parth Dali**, our AI Studio Coach at Break Through Tech, for their guidance throughout the project. Thanks also to the **Break Through Tech AI Program** and to **The Atticus Project** for making CUAD freely available.
