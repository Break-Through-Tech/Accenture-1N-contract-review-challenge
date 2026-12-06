"""Streamlit demo: contract risk review on the 82 validation contracts (issue #46).

Run from the repository root:

    streamlit run notebooks/demo_app.py

Shows one contract end to end: clauses the model found -> evidence in context -> rule-based risk score,
Low/Medium/High bucket, confidence and reasons -> "Not found - check" flags -> review priority (#39), plus the
review queue over all 82 validation contracts. Uses saved model output only (see demo_data.py), so no GPU or model weights are needed. The theme is
in notebooks/.streamlit/config.toml.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd
import streamlit as st

import demo_data as D
import risk_rules as R

st.set_page_config(page_title="Contract risk review", page_icon=":material/policy:", layout="wide")

REPORT = ":material/description: Contract report"
QUEUE = ":material/format_list_numbered: Review queue"
ABOUT = ":material/info: How it works"
BUCKET_STYLE = {   # badge color and icon; the bucket name is always shown as text too
    "High": ("red", ":material/error:"),
    "Medium": ("orange", ":material/warning:"),
    "Low": ("green", ":material/check_circle:"),
}
PRIORITY_STYLE = {
    "Review first": ("red", ":material/priority_high:"),
    "Normal": ("blue", ":material/inbox:"),
    "Low": ("green", ":material/check_circle:"),
}
CONFIDENCE_HELP = ("How often a clause like this was really in the contract on the 66 tune contracts, from whether "
                   "wording typical of the clause was found and the model probability (High ≥ 90%, Medium ≥ 60%, "
                   "else Low). It says whether the clause is there, not whether its risk score is right.")
STATUS_ICON = {"Found, matches": ":material/check_circle:", "Found, not in": ":material/help:",
               "Missed": ":material/cancel:"}


# Local modules the cached data is built from. st.cache_data only notices changes to the cached function's own
# code, so without this a running app keeps serving tables built by older code after a git pull.
DATA_SOURCES = ("demo_data.py", "risk_rules.py", "risk_validation_set.py", "cuad_cleaning.py", "clause_confidence.py",
                "contract_scoring.py", "triage_pipeline.py", "evidence_span_extraction.py", "predict.py",
                "chunking_util.py")


def code_fingerprint() -> str:
    digest = hashlib.sha256()
    for name in DATA_SOURCES:
        digest.update((Path(__file__).resolve().parent / name).read_bytes())
    return digest.hexdigest()


@st.cache_data(show_spinner="Loading contracts, model output and risk rules…")
def data(code_version: str):
    """``code_version`` is only part of the cache key: new data/rules code means a fresh load."""
    return D.load_demo_data()


def md_escape(text: str) -> str:
    """Show contract text literally in Markdown (no bold/italics, links, math or :directives:)."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|$~<>:])", r"\\\1", text)


def short_name(contract_id: str, limit: int) -> str:
    return contract_id if len(contract_id) <= limit else contract_id[: limit - 1] + "…"


def bucket_badge(bucket: str, score: float | None = None) -> None:
    color, icon = BUCKET_STYLE[bucket]
    st.badge(f"{bucket} risk" + (f" · {score:g}/5" if score is not None else ""), icon=icon, color=color)


def reasons_list(reasons: str) -> None:
    shown = [r for r in reasons.split(" | ") if not r.startswith("Model confidence is low")]   # Confidence covers it
    st.markdown("\n".join(f"- {md_escape(r)}" for r in shown))


def confidence_text(row) -> str:
    return f"{row.confidence_label} confidence ({row.confidence:.0%})"


def unconfirmed_note(row, text: str) -> None:
    where = f" It's {row.look_near}." if row.look_near else ""
    st.info("The model flagged a passage for this clause type, but no wording typical of it was found there, so no "
            "evidence is highlighted and the score is the clause type's base weight. Check whether the clause is "
            f"really in the contract.{where}", icon=":material/help:")
    if not pd.isna(row.passage_start):
        st.caption("The flagged passage (nothing in it is highlighted, because nothing matched):")
        with st.container(border=True, height=220):
            st.html(D.highlight_html(text, [(int(row.passage_start), int(row.passage_end))], context=600, mark=False))


def evidence_block(text: str, spans: pd.DataFrame) -> None:
    with st.container(border=True):
        # Inline highlighting inside contract text has no native element; the HTML is escaped in demo_data.
        st.html(D.highlight_html(text, list(zip(spans["start"], spans["end"]))))


pred, texts, clause_scores, contract_flags, queue, gold = data(code_fingerprint())
ids = queue["contract_id"].tolist()
rank = dict(zip(queue["contract_id"], queue["rank"]))
st.session_state.setdefault("contract", ids[0])


def open_from_queue() -> None:
    """Review queue "Open" button: show that contract's report."""
    click = st.session_state.queue_open
    if click is not None:
        st.session_state.contract = ids[click.row]
        st.session_state.view = REPORT


# ----------------------------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### :material/policy: Contract risk review")
    st.caption("CUAD validation contracts · Break Through Tech AI Studio × Accenture")
    st.selectbox("Contract (in review order)", ids, key="contract",
                 format_func=lambda c: f"#{rank[c]} · {short_name(c, 48)}")
    compare = st.toggle("Compare with CUAD expert labels", key="compare",
                        help="Shows which clauses the model found, missed or flagged by mistake, "
                             "using the human labels that come with CUAD.")
    st.space("small")
    st.caption("**Risk buckets** from the team's rules: High = score 4–5, Medium = 3, Low = 1–2. "
               "A triage aid for reviewers, not legal advice.")

report_tab, queue_tab, about_tab = st.tabs([REPORT, QUEUE, ABOUT], key="view", on_change="rerun")

# ----------------------------------------------------------------------------------------------- report
if report_tab.open:
    with report_tab:
        contract_id = st.session_state.contract
        q = queue.set_index("contract_id").loc[contract_id]
        mine = clause_scores[clause_scores["contract_id"] == contract_id]
        risk = mine[mine["weight"] > 0].sort_values(["score", "weight"], ascending=False)
        cap = mine[mine["category"] == R.CAP]
        spans = pred[pred["contract_id"] == contract_id]
        text = texts[contract_id]

        st.subheader(short_name(contract_id, 90))
        with st.container(horizontal=True, vertical_alignment="center"):
            color, icon = PRIORITY_STYLE[q["priority"]]
            st.badge(q["priority"], icon=icon, color=color)
            if q["max_score"] > 0:
                bucket_badge(q["highest_bucket"], q["max_score"])
            else:
                st.badge("No risk clauses found", icon=":material/remove:", color="gray")
            st.caption(f"Review order #{rank[contract_id]} of {len(queue)} · {len(text):,} characters")
        st.caption(q["priority_reason"])

        with st.grid(4):
            st.metric("Review priority", q["priority"], border=True,
                      help="Review first at 8+ risk points. Low needs at most 1 point, no High clause and nothing "
                           "to check. Everything else is Normal (issue #39).")
            st.metric("Risk points", f"{q['risk_points']:g}", border=True,
                      help="Each risk clause adds how far its score sits above Low: 3 → 1 point, 4 → 2, 5 → 3.")
            st.metric("High-risk clauses", int(q["n_high_clauses"]), border=True)
            st.metric("Items to check", int(q["n_not_found_flags"]), border=True,
                      help="Protections the model didn't find, which a reviewer should confirm.")

        for flag in filter(None, q["not_found_flags"].split(" | ")):
            st.warning(flag, icon=":material/search_off:", title="Not found — check")

        st.markdown("#### Risk clauses")
        if risk.empty:
            st.caption("The model found none of the 13 risk-scored clause types in this contract.")
        else:
            st.caption("Each clause shows its risk score and a confidence that the clause is really there.",
                       help=CONFIDENCE_HELP)
        for row in risk.itertuples(index=False):
            cat_spans = spans[(spans["category"] == row.category) & (spans["method"] != D.FALLBACK_METHOD)]
            color, icon = BUCKET_STYLE[row.bucket]
            label = (f"**{row.category}** · :{color}[{row.bucket} risk · {row.score:g}/5] · {confidence_text(row)}"
                     + ("" if row.confirmed else " · unconfirmed"))
            with st.expander(label, icon=icon, expanded=row.bucket == "High"):
                st.markdown("**Why this score**")
                reasons_list(row.reasons)
                st.caption(f"{confidence_text(row)} · model probability {row.prob:.2f}", help=CONFIDENCE_HELP)
                st.markdown("**Evidence in the contract**")
                if row.confirmed:
                    evidence_block(text, cat_spans)
                else:
                    unconfirmed_note(row, text)

        if not cap.empty:
            st.markdown("#### Limitation of liability")
            cap_row = next(cap.itertuples(index=False))
            with st.expander(f"**Cap On Liability** · flag only, not scored · {confidence_text(cap_row)}",
                             icon=":material/shield:"):
                reasons_list(cap_row.reasons)
                st.caption(f"{confidence_text(cap_row)} · model probability {cap_row.prob:.2f}", help=CONFIDENCE_HELP)
                if cap_row.confirmed:
                    evidence_block(text, spans[(spans["category"] == R.CAP) & (spans["method"] != D.FALLBACK_METHOD)])
                else:
                    unconfirmed_note(cap_row, text)

        info = D.other_clauses(spans)
        if not info.empty:
            st.markdown("#### Other clauses found")
            st.caption("Detected and shown for information; these clause types aren't risk-scored.")
            st.dataframe(info, hide_index=True, alt="Other clause types found in this contract, with evidence",
                         column_order=["category", "confidence_label", "confidence", "evidence"],
                         column_config={
                             "category": st.column_config.TextColumn("Clause type", width="medium"),
                             "confidence_label": st.column_config.TextColumn("Confidence", width="small",
                                                                             help=CONFIDENCE_HELP),
                             "confidence": st.column_config.ProgressColumn(
                                 "Really there (tune)", min_value=0.0, max_value=1.0, format="percent", width="small"),
                             "evidence": st.column_config.TextColumn("Evidence", width="large")})

        if compare:
            st.markdown("#### Model vs. CUAD expert labels")
            status = D.category_status(contract_id, pred, gold)
            with st.container(horizontal=True):
                for prefix, color, name in (("Found, matches", "green", "Matches"),
                                            ("Found, not in", "orange", "Possible false alarms"),
                                            ("Missed", "red", "Missed")):
                    n = int(status["status"].str.startswith(prefix).sum())
                    st.badge(f"{name}: {n}", icon=STATUS_ICON[prefix], color=color)
            st.dataframe(status, hide_index=True,
                         alt="Each clause type the model found or the CUAD experts labelled, and whether they agree",
                         column_config={"category": "Clause type", "status": "Result",
                                        "risk_scored": st.column_config.CheckboxColumn("Risk-scored type")})

# ----------------------------------------------------------------------------------------------- queue
if queue_tab.open:
    with queue_tab:
        st.markdown("#### Which contracts to open first")
        with st.grid(4):
            st.metric("Contracts", len(queue), border=True)
            st.metric("Review first", int((queue["priority"] == "Review first").sum()), border=True)
            st.metric("Low priority", int((queue["priority"] == "Low").sum()), border=True)
            st.metric("With items to check", int((queue["n_not_found_flags"] > 0).sum()), border=True)
        st.caption("Ordered by review priority, then risk points (issue #39). Review first = 8+ risk points; Low = at "
                   "most 1 point, no High clause and nothing to check. Unconfirmed clauses count at their base weight.")
        table = queue.assign(open=":material/open_in_new: Open")
        st.dataframe(
            table, hide_index=True, height=520, alt="All 82 validation contracts in review order",
            column_order=["open", "rank", "contract_id", "priority", "risk_points", "n_high_clauses",
                          "n_risk_clauses", "n_unconfirmed", "top_category", "n_not_found_flags"],
            column_config={
                "open": st.column_config.ButtonColumn("Report", key="queue_open", on_click=open_from_queue,
                                                      pinned=True, help="Open this contract's report"),
                "rank": st.column_config.NumberColumn("#", width="small", pinned=True),
                "contract_id": st.column_config.TextColumn("Contract", width="large"),
                "priority": st.column_config.TextColumn("Priority", width="small"),
                "risk_points": st.column_config.NumberColumn("Risk points", format="%g", width="small"),
                "n_high_clauses": st.column_config.NumberColumn("High-risk clauses", width="small"),
                "n_risk_clauses": st.column_config.NumberColumn("Risk clauses", width="small"),
                "n_unconfirmed": st.column_config.NumberColumn(
                    "Unconfirmed", width="small", help="Risk clauses flagged without wording typical of them"),
                "top_category": st.column_config.TextColumn("Riskiest clause"),
                "n_not_found_flags": st.column_config.NumberColumn("Items to check", width="small"),
            })

# ----------------------------------------------------------------------------------------------- about
if about_tab.open:
    with about_tab:
        st.markdown("""
#### Pipeline
**Contract text → chunks (≤768 tokens) → ModernBERT clause classifier (41 categories) → evidence sentences →
rule-based risk score, bucket and confidence, with reasons → review priority**

| Stage | What it is | Where |
|---|---|---|
| Clause detection | Mean of two fine-tuned ModernBERT-base models (`v2_biasinit` + `v1_6ep`), per-category cutoffs picked on 66 tune contracts | `results/error_analysis/`, `notebooks/predict.py` |
| Evidence | Regex cues pick sentences inside each flagged passage | `notebooks/evidence_span_extraction.py` |
| Risk score | 13 scored clause types, base weight 1–5 adjusted ±2 by text signals, every point explained | `notebooks/risk_rules.py`, `docs/risk_factors.md` |
| Risk bucket | High = 4–5, Medium = 3, Low = 1–2, set from the score distribution on training contracts | `docs/risk_bucket_thresholds.md` |
| Confidence | How often a clause like this was really in the contract on tune: 97% when its wording was found and the model probability ≥ 0.5, down to 54% when no wording was found and the probability < 0.5. Clauses without wording are unconfirmed: no evidence shown, base-weight score | `notebooks/clause_confidence.py`, `docs/contract_scoring.md` |
| Review priority | Risk points (score above Low, summed): Review first at 8+, Low at ≤ 1 with no High clause and nothing to check | `notebooks/contract_scoring.py`, `docs/contract_scoring.md` |

#### How good is it? (82 validation contracts)
| | Macro F1 | Micro F1 | Macro AP |
|---|---|---|---|
| TF-IDF + logistic regression baseline | 0.371 | 0.433 | 0.408 |
| **ModernBERT ensemble (this demo)** | **0.559** | **0.664** | **0.593** |

Per-category cutoffs picked on tune for both models (`results/error_analysis/experiment_log.csv`).
The evidence sentences touch 51% of the expert-labelled spans, and 33% of them overlap one
(`results/evidence_span_extraction/regex/summary.json`).

#### Limitations
- **Risk scores are the team's rules, not legal advice.** Against the team's hand scores (#36, #37) they agree
  only weakly (Spearman 0.27) and over-rate: 33 of 76 clauses High vs 16 for the annotators
  (`results/rule_validation/README.md`).
- **"Not found — check" may be a model miss.** At these cutoffs the classifier finds 70% of labelled clause
  passages (micro recall 0.698).
- **Confidence is about whether a clause is there**, not whether its risk score is right. It was measured on
  66 tune contracts, so it's an estimate.
- **Rules can't tell which party a clause favours,** so scores measure how much attention a clause needs.
- Only validation contracts are shown; `test.json` is reserved for the final evaluation.
""")
