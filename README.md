# Accenture Contract Review Challenge

> 💡 **Note for the team:** This README will be updated throughout AI Studio as the project progresses. Sections that are still in development retain the original template guidance for future completion.

---

### 👥 **Team Members**

| Name           | GitHub Handle    | Contribution |
| -------------- | ---------------- | ------------ |
| Albert Yorn    | @albrtyrn        |              |
| Josiah De Leon | @josweon         |              |
| Alec Borque    | @AlecDerinBorque |              |
| Dunni DK.      | @dunni14.        |              |
| Isabella W     | @isa9955         |              |
| Arielle M.     | @ariellemak      |              |
---

## 🎯 **Project Highlights**

**Example:**

* Developed a machine learning model using `[model type/technique]` to address `[challenge project task]`.
* Achieved `[key metric or result]`, demonstrating `[value or impact]` for `[host company]`.
* Generated actionable insights to inform business decisions at `[host company or stakeholders]`.
* Implemented `[specific methodology]` to address industry constraints or expectations.

---

## 👩🏽‍💻 **Setup and Installation**

**Provide step-by-step instructions so someone else can run your code and reproduce your results. Depending on your setup, include:**

* How to clone the repository
* How to install dependencies
* How to set up the environment
* How to access the dataset(s)
* How to run the notebook or scripts

---

## 🏗️ **Project Overview**

This project is part of the **Break Through Tech AI Program** and is being completed in partnership with **Accenture**.

The goal of the project is to build a machine learning system that can assist with **contract review and risk identification**. Using the **Contract Understanding Atticus Dataset (CUAD)**, the project focuses on identifying important contractual clauses and supporting the automated analysis of legal agreements.

The project will explore a pipeline that can:

* Detect and classify clauses within contracts.
* Identify contract language associated with predefined legal categories.
* Evaluate model performance across different clause types.
* Support downstream contract triage and risk-review workflows.

Contract review is traditionally a time-intensive process requiring manual analysis of large legal documents. A reliable automated system could help reduce review time, surface potentially important clauses earlier, and support legal and business teams in prioritizing contracts that require closer examination.

---

## 📊 **Data Exploration**

The project uses the **Contract Understanding Atticus Dataset (CUAD)**, a legal contract dataset designed for machine learning research in contract review.

CUAD contains:

* **510 commercial contracts**
* **41 legal clause categories**
* Human-annotated contract clauses and associated labels
* Official training and testing splits

Initial work will focus on understanding the structure of the dataset, examining the distribution of clause categories, and identifying challenges such as **class imbalance** and variation in contract language.

**You might consider describing the following (as applicable):**

* Data exploration and preprocessing approaches
* Insights from your Exploratory Data Analysis (EDA)
* Challenges and assumptions when working with the dataset(s)

**Potential visualizations to include:**

* Plots, charts, heatmaps, feature visualizations, sample dataset images

---

## 🧠 **Model Development**

The initial modeling phase will establish a simple baseline before exploring more advanced approaches.

The current planned baseline is:

* **TF-IDF features**
* **Logistic Regression classifier**
* Evaluation using clause-level predictions and classification metrics

Future modeling work may explore transformer-based NLP models or other approaches for improved contract clause classification.

**You might consider describing the following (as applicable):**

* Feature selection and Hyperparameter tuning strategies
* Training setup (e.g., % of data for training/validation, evaluation metric, baseline performance)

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

Specify how your project can be used by others. Choose an appropriate license and link it here (e.g., MIT, Apache 2.0). Make sure your Challenge Advisor approves of the selected license type.

**Example:**
This project is licensed under the MIT License.

---

## 📄 **References** (Optional but encouraged)

Cite relevant papers, articles, or resources that supported your project.

---

## 🙏 **Acknowledgements** (Optional but encouraged)

Thank your Challenge Advisor, host company representatives, TA, and others who supported your project.
