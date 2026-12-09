"""CreditLens Streamlit UI: score an applicant, explore what-ifs and review the model."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "reports" / "figures"
METRICS = ROOT / "reports" / "metrics"
DAYS_PER_YEAR = 365.25
NOT_EMPLOYED = 365243  # the dataset's DAYS_EMPLOYED code for pensioners / unemployed
DECISION_COLORS = {"APPROVE": "#2e7d32", "REVIEW": "#ef6c00", "REJECT": "#c62828"}

# Human-friendly labels. DAYS_* fields are entered in years and converted back.
LABELS = {
    "EXT_SOURCE_1": "External score 1 (0-1)",
    "EXT_SOURCE_2": "External score 2 (0-1)",
    "EXT_SOURCE_3": "External score 3 (0-1)",
    "DAYS_BIRTH": "Age (years)",
    "DAYS_EMPLOYED": "Years employed",
    "DAYS_ID_PUBLISH": "Years since ID document issued",
    "DAYS_REGISTRATION": "Years since registration change",
    "DAYS_LAST_PHONE_CHANGE": "Years since phone change",
    "AMT_INCOME_TOTAL": "Annual income",
    "AMT_CREDIT": "Credit amount",
    "AMT_ANNUITY": "Loan annuity (yearly payment)",
    "AMT_GOODS_PRICE": "Price of goods",
    "OWN_CAR_AGE": "Car age (years)",
    "CODE_GENDER": "Gender",
    "NAME_EDUCATION_TYPE": "Education",
    "NAME_INCOME_TYPE": "Income type",
    "NAME_FAMILY_STATUS": "Family status",
    "OCCUPATION_TYPE": "Occupation",
    "ORGANIZATION_TYPE": "Employer type",
    "NAME_CONTRACT_TYPE": "Contract type",
    "REGION_RATING_CLIENT_W_CITY": "Region rating incl. city (1-3)",
    "REGION_POPULATION_RELATIVE": "Region population (relative)",
}

st.set_page_config(page_title="CreditLens", layout="wide")


def label(name: str) -> str:
    """Friendly label for an input field."""
    return LABELS.get(name, name.replace("_", " ").title())


def is_days(field: dict) -> bool:
    """DAYS_* fields are negative day counts, shown to people as positive years."""
    return field["name"].startswith("DAYS_")


def years_to_days(years: float, field: dict) -> int | float:
    """Positive years -> the API's negative day count (whole days for integer fields)."""
    days = -years * DAYS_PER_YEAR
    return int(round(days)) if field["type"] == "integer" else round(days, 1)


@st.cache_data(ttl=60)
def fetch_model_info(api_url: str) -> dict:
    """GET /model-info."""
    r = requests.get(f"{api_url}/model-info", timeout=20)
    r.raise_for_status()
    return r.json()


def post(api_url: str, path: str, payload: dict) -> tuple[dict | None, str | None]:
    """POST to the API; return (json, None) or (None, readable error)."""
    try:
        r = requests.post(f"{api_url}{path}", json=payload, timeout=60)
    except requests.RequestException as exc:
        return None, f"Could not reach the API: {exc}"
    if r.status_code == 422:
        details = r.json().get("detail", [])
        msgs = [
            f"• {'.'.join(str(x) for x in d.get('loc', [])[1:])}: {d.get('msg')}" for d in details
        ]
        return None, "Validation failed:\n" + "\n".join(msgs)
    if not r.ok:
        return None, f"API error {r.status_code}: {r.text[:300]}"
    return r.json(), None


def field_input(field: dict, key: str):
    """Render one form widget from the API's input schema; returns the API value."""
    name = field["name"]
    if field["type"] == "category":
        options = field.get("categories", [])
        choices = (["(missing)"] if field.get("nullable") else []) + options
        val = st.selectbox(label(name), choices, index=1 if field.get("nullable") else 0, key=key)
        return None if val == "(missing)" else val
    lo, hi, med = field["p01"], field["p99"], field["median"]
    if is_days(field):
        if name == "DAYS_EMPLOYED" and st.checkbox(
            "Not employed (pensioner, unemployed)", key=f"{key}_none"
        ):
            return NOT_EMPLOYED
        lo, hi = min(lo, 0.0), min(hi, 0.0)
        years_hi = max(-lo / DAYS_PER_YEAR, -hi / DAYS_PER_YEAR)
        years = st.number_input(
            label(name),
            min_value=0.0,
            max_value=float(max(years_hi * 1.5, 1.0)),
            value=float(round(-min(med, 0.0) / DAYS_PER_YEAR, 1)),
            step=0.5,
            key=key,
        )
        return years_to_days(years, field)
    if name.startswith("EXT_SOURCE"):
        return st.slider(label(name), 0.0, 1.0, float(round(med, 2)), 0.01, key=key)
    is_int = field["type"] == "integer"
    step = 1.0 if is_int else max((hi - lo) / 100, 0.001)
    value = st.number_input(
        label(name),
        min_value=float(min(field["min"], 0.0)) if field["min"] >= 0 else float(field["min"]),
        max_value=float(field["max"] * 2),
        value=float(med),
        step=float(step),
        key=key,
    )
    return int(value) if is_int else value


def gauge(pd_value: float, band: list[float]) -> go.Figure:
    """Plotly gauge with APPROVE / REVIEW / REJECT zones."""
    top = max(0.5, band[1] * 2, pd_value * 1.2)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pd_value * 100,
            number={"suffix": "%", "valueformat": ".1f"},
            title={"text": "Probability of default"},
            gauge={
                "axis": {"range": [0, top * 100]},
                "bar": {"color": "#263238"},
                "steps": [
                    {"range": [0, band[0] * 100], "color": "#c8e6c9"},
                    {"range": [band[0] * 100, band[1] * 100], "color": "#ffe0b2"},
                    {"range": [band[1] * 100, top * 100], "color": "#ffcdd2"},
                ],
            },
        )
    )
    fig.update_layout(height=280, margin={"t": 60, "b": 10, "l": 30, "r": 30})
    return fig


def reasons_chart(reasons: list[dict]) -> go.Figure:
    """Horizontal bars of the top reason codes."""
    reasons = list(reversed(reasons))
    fig = go.Figure(
        go.Bar(
            x=[r["impact"] for r in reasons],
            y=[r["feature"] for r in reasons],
            orientation="h",
            marker_color="#c62828",
        )
    )
    fig.update_layout(
        height=240,
        title="Top reasons pushing toward default (SHAP, log-odds)",
        margin={"t": 50, "b": 30, "l": 10, "r": 10},
    )
    return fig


# ---------------------------------------------------------------- sidebar
st.sidebar.title("CreditLens")
api_url = st.sidebar.text_input(
    "API URL", os.environ.get("API_URL", "http://localhost:8080")
).rstrip("/")
try:
    info = fetch_model_info(api_url)
except requests.RequestException as exc:
    st.error(f"Cannot load /model-info from {api_url}: {exc}")
    st.stop()

band = info["band"]
st.sidebar.markdown(f"**Model:** `{info['model_version']}`")
st.sidebar.markdown(
    f"**Decision rule:** APPROVE if PD < {band[0]:.1%}, REVIEW up to {band[1]:.1%}, else REJECT "
    f"(t* = {info['threshold']:.1%})"
)
tm = info.get("test_metrics", {})
if tm:
    st.sidebar.metric("Test ROC-AUC", f"{tm['roc_auc']:.3f}")
st.sidebar.caption("Demo on a public competition dataset. Not for real credit decisions.")

fields = info["input_fields"]
tab_score, tab_whatif, tab_model = st.tabs(["Score an applicant", "What-if", "Model"])

# ---------------------------------------------------------------- score tab
with tab_score:
    st.header("Score an applicant")
    with st.form("applicant"):
        cols = st.columns(3)
        payload = {}
        for i, field in enumerate(fields):
            with cols[i % 3]:
                payload[field["name"]] = field_input(field, f"f_{field['name']}")
        submitted = st.form_submit_button("Score", type="primary")
    if submitted:
        clean = {k: v for k, v in payload.items() if v is not None}
        res, err = post(api_url, "/predict", clean)
        if err:
            st.error(err)
        else:
            st.session_state["last_payload"] = clean
            c1, c2 = st.columns([1, 1])
            with c1:
                st.plotly_chart(gauge(res["probability_of_default"], band), width="stretch")
                color = DECISION_COLORS[res["decision"]]
                st.markdown(
                    f"<div style='text-align:center;font-size:1.6rem;font-weight:700;color:white;"
                    f"background:{color};border-radius:8px;padding:8px'>{res['decision']}</div>",
                    unsafe_allow_html=True,
                )
            with c2:
                if res["reasons"]:
                    st.plotly_chart(reasons_chart(res["reasons"]), width="stretch")
                else:
                    st.info("No features push this applicant toward default.")
                st.caption(f"Request ID `{res['request_id']}` · model `{res['model_version']}`")

# ---------------------------------------------------------------- what-if tab
with tab_whatif:
    st.header("What-if analysis")
    base = st.session_state.get("last_payload")
    if not base:
        st.info("Score an applicant first; the what-if sweep starts from that application.")
    else:
        numeric = [f for f in fields if f["type"] != "category"]
        choice = st.selectbox("Feature to sweep", [f["name"] for f in numeric], format_func=label)
        field = next(f for f in numeric if f["name"] == choice)
        lo, hi = field["p01"], field["p99"]
        if choice.startswith("EXT_SOURCE"):
            lo, hi = 0.0, 1.0
        if is_days(field):
            hi = min(hi, 0.0)  # skip the 'not employed' code; day counts are <= 0
        grid = np.linspace(lo, hi, 25)
        if field["type"] == "integer":
            grid = np.unique(np.round(grid).astype(int))
        apps = [
            {**base, choice: (int(v) if field["type"] == "integer" else float(v))} for v in grid
        ]
        res, err = post(api_url, "/predict/batch", {"applications": apps})
        if err:
            st.error(err)
        else:
            pds = [r["probability_of_default"] for r in res["predictions"]]
            x = -grid / DAYS_PER_YEAR if is_days(field) else grid
            fig = go.Figure(go.Scatter(x=x, y=pds, mode="lines+markers", name="PD"))
            fig.add_hline(y=info["threshold"], line_dash="dash", annotation_text="t*")
            fig.add_hrect(y0=band[0], y1=band[1], fillcolor="orange", opacity=0.15, line_width=0)
            fig.update_layout(
                xaxis_title=label(choice), yaxis_title="Probability of default", height=420
            )
            st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- model tab
with tab_model:
    st.header("Model")
    test_path = METRICS / "test_metrics.json"
    trade_path = METRICS / "serving_tradeoff.json"
    if test_path.exists():
        t = json.loads(test_path.read_text())
        m, ci = t["metrics_calibrated"], t["ci_95"]
        st.subheader("Full model on the locked test set")
        cols = st.columns(4)
        for col, key in zip(cols, ["roc_auc", "pr_auc", "ks"], strict=False):
            col.metric(
                key.upper().replace("_", "-"),
                f"{m[key]:.3f}",
                help=f"95% CI [{ci[key]['lower']:.3f}, {ci[key]['upper']:.3f}]",
            )
        cols[3].metric("Brier", f"{m['brier']:.4f}")
    if trade_path.exists():
        tr = json.loads(trade_path.read_text())
        st.subheader("Serving model vs full model (TEST)")
        st.dataframe(
            pd.DataFrame(
                {"full model": tr["full_model"], "serving model": tr["serving_model"]}
            ).T.round(4)
        )
        st.caption(
            f"The API takes {tr['n_serving_features']} application-form fields; the full model also "
            "uses credit-bureau and repayment history, which would come from a feature store."
        )
    st.subheader("Why this threshold?")
    st.markdown(
        f"A missed defaulter costs **{info['costs']['c_fn']:g}×** a wrongly rejected good customer, so "
        f"the cost-minimising cut-off is t* = {info['threshold']:.1%}, far below 0.5. Applications "
        f"within ±{(band[1] - band[0]) / 2:.0%} of t* go to manual REVIEW."
    )
    for img, caption in (
        ("cost_vs_threshold.png", "Expected cost per applicant vs threshold"),
        ("shap_summary.png", "Global SHAP summary (full model)"),
    ):
        if (FIGURES / img).exists():
            st.image(str(FIGURES / img), caption=caption)
