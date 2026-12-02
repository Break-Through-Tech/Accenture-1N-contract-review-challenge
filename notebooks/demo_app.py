"""Streamlit demo: contract risk review on the 82 validation contracts (issue #46).

Run from the repository root:

    streamlit run notebooks/demo_app.py

Shows one contract end to end: clauses the model found -> evidence in context -> rule-based risk score and
reasons -> "Not found - check" flags, plus a review queue over all 82 validation contracts. Uses saved model
output only (see demo_data.py), so no GPU or model weights are needed.
"""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

import demo_data as D
import risk_rules as R

st.set_page_config(page_title="Contract Risk Review", page_icon="📄", layout="wide")


@st.cache_data(show_spinner="Loading contracts, model output and risk rules…")
def data():
    return D.load_demo_data()


def short_name(contract_id: str, limit: int = 70) -> str:
    return contract_id if len(contract_id) <= limit else contract_id[: limit - 1] + "…"


def score_badge(score: float) -> str:
    return "🔴" if score >= 5 else "🟠" if score >= D.HIGH_SCORE else "🟡" if score >= 3 else "🟢"


def reasons_html(reasons: str) -> str:
    items = "".join(f"<li>{html.escape(r)}</li>" for r in reasons.split(" | "))
    return f'<ul style="margin: 0 0 0.5rem 1.1rem; padding: 0;">{items}</ul>'


pred, texts, clause_scores, contract_flags, queue, gold = data()

# ----------------------------------------------------------------------------------------------- sidebar
st.sidebar.title("📄 Contract Risk Review")
st.sidebar.caption("Accenture × Break Through Tech AI Studio · CUAD validation contracts")
options = queue["contract_id"].tolist()
rank = dict(zip(queue["contract_id"], queue["rank"]))
max_score = dict(zip(queue["contract_id"], queue["max_score"]))
contract_id = st.sidebar.selectbox(
    "Contract (in review order)", options,
    format_func=lambda c: f"#{rank[c]} · {score_badge(max_score[c])} {short_name(c, 55)}")
compare = st.sidebar.toggle("Compare with CUAD expert labels", value=False,
                            help="Shows which clauses the model found or missed, using the human labels in CUAD.")
st.sidebar.divider()
st.sidebar.caption("Score legend: 🔴 5 · 🟠 4 · 🟡 3 · 🟢 1–2 (from the team's risk-factor table, "
                   "docs/risk_factors.md). Risk scores are rule-based, not legal advice.")

report_tab, queue_tab, about_tab = st.tabs(["Contract report", "Review queue", "How it works"])

# ----------------------------------------------------------------------------------------------- report
with report_tab:
    flags_row = contract_flags.set_index("contract_id").loc[contract_id]
    q = queue.set_index("contract_id").loc[contract_id]
    mine = clause_scores[clause_scores["contract_id"] == contract_id]
    risk = mine[mine["weight"] > 0].sort_values(["score", "weight"], ascending=False)
    cap = mine[mine["category"] == R.CAP]
    spans = pred[pred["contract_id"] == contract_id]
    text = texts[contract_id]

    st.subheader(contract_id)
    st.caption(f"Review order #{rank[contract_id]} of {len(queue)} · {len(text):,} characters")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Highest clause score", f"{q['max_score']:g} / 5" if q["max_score"] else "–")
    c2.metric("Clauses scored 4–5", int(q["n_high_clauses"]))
    c3.metric("Risk clauses found", int(q["n_risk_clauses"]))
    c4.metric("“Not found — check” flags", int(q["n_not_found_flags"]))

    for flag in filter(None, flags_row["not_found_flags"].split(" | ")):
        st.warning(flag, icon="⚠️")

    st.markdown("#### Risk clauses")
    if risk.empty:
        st.info("The model found none of the 13 risk-scored clause types in this contract.")
    for row in risk.itertuples(index=False):
        cat_spans = spans[spans["category"] == row.category]
        fallback = (cat_spans["method"] == D.FALLBACK_METHOD).all()
        label = f"{score_badge(row.score)} **{row.score:g}/5 · {row.category}** · model confidence {row.prob:.0%}"
        with st.expander(label, expanded=row.score >= D.HIGH_SCORE):
            st.markdown("**Why this score**")
            st.html(reasons_html(row.reasons))
            st.markdown("**Evidence in the contract**")
            if fallback:
                st.caption("No category cue matched, so this is the longest sentence of the flagged passage. "
                           "The real clause may be nearby.")
            st.html(D.highlight_html(text, list(zip(cat_spans["start"], cat_spans["end"]))))

    if not cap.empty:
        st.markdown("#### Limitation of liability (flag only, not scored)")
        cap_row = cap.iloc[0]
        cap_spans = spans[spans["category"] == R.CAP]
        with st.expander(f"Cap On Liability · model confidence {cap_row['prob']:.0%}"):
            st.html(reasons_html(cap_row["reasons"]))
            st.html(D.highlight_html(text, list(zip(cap_spans["start"], cap_spans["end"]))))

    other = spans[~spans["category"].isin(set(R.RULES) | {R.CAP})]
    if not other.empty:
        st.markdown("#### Other clauses found (for information, not risk-scored)")
        info = (other.groupby("category")
                .agg(confidence=("prob", "max"), evidence=("evidence_text", "first")).reset_index())
        info["evidence"] = info["evidence"].str.slice(0, 220)
        st.dataframe(info, hide_index=True, width="stretch",
                     column_config={"confidence": st.column_config.ProgressColumn(
                         "model confidence", min_value=0.0, max_value=1.0, format="%.2f")})

    if compare:
        st.markdown("#### Model vs. CUAD expert labels")
        status = D.category_status(contract_id, pred, gold)
        counts = status["status"].value_counts()
        st.caption(" · ".join(f"{k}: {v}" for k, v in counts.items()))
        st.dataframe(status, hide_index=True, width="stretch")

# ----------------------------------------------------------------------------------------------- queue
with queue_tab:
    st.markdown("#### Which contracts to open first")
    st.caption("Provisional order: highest clause score, then number of clauses scored 4–5, then number of risk "
               "clauses. It will be replaced by the contract-level triage score from issue #39.")
    st.dataframe(queue, hide_index=True, width="stretch", height=560,
                 column_config={"max_score": st.column_config.NumberColumn("highest score", format="%g"),
                                "n_high_clauses": "clauses 4–5", "n_risk_clauses": "risk clauses",
                                "n_not_found_flags": "not-found flags", "not_found_flags": "flags"})

# ----------------------------------------------------------------------------------------------- about
with about_tab:
    st.markdown("""
#### Pipeline
**Contract text → chunks (≤768 tokens) → ModernBERT clause classifier (41 categories) → evidence sentences →
rule-based risk score with reasons → review order**

| Stage | What it is | Where |
|---|---|---|
| Clause detection | Mean of two fine-tuned ModernBERT-base models (`v2_biasinit` + `v1_6ep`), per-category cutoffs picked on 66 tune contracts | `results/error_analysis/`, `notebooks/predict.py` |
| Evidence | Regex cues pick sentences inside each flagged passage | `notebooks/evidence_span_extraction.py` |
| Risk | 13 scored clause types, base weight 1–5 adjusted ±2 by text signals, every point explained | `notebooks/risk_rules.py`, `docs/risk_factors.md` |

#### How good is it? (82 validation contracts)
| | Macro F1 | Micro F1 | Macro AP |
|---|---|---|---|
| TF-IDF + logistic regression baseline | 0.371 | 0.433 | 0.408 |
| **ModernBERT ensemble (this demo)** | **0.559** | **0.664** | **0.593** |

Per-category cutoffs picked on tune for both models (`results/error_analysis/experiment_log.csv`).
The evidence sentences touch 42% of the expert-labelled spans, and 32% of them overlap one
(`results/evidence_span_extraction/regex/summary.json`).

#### Limitations
- **Risk scores are the team's rules, not legal advice.** The weights haven't been validated yet: the team
  annotation set (#36) and its comparison with the rules (#37) are in progress.
- **"Not found — check" may be a model miss.** At these cutoffs the classifier finds 70% of labelled clause passages (micro recall 0.698).
- **Model confidence is per passage** (about 750 tokens), not per highlighted sentence.
- **Rules can't tell which party a clause favours,** so scores measure how much attention a clause needs.
- Only validation contracts are shown; `test.json` is reserved for the final evaluation.
""")
