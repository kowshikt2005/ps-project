"""Streamlit evidence explorer for the local educational credit-risk model."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.data.german_credit import (  # noqa: E402
    CATEGORICAL_OPTIONS,
    DEMO_APPLICANT,
    FEATURE_LABELS,
    NUMERIC_FEATURES,
)

API_URL = os.getenv("XAI_API_URL", "http://127.0.0.1:8000")


def apply_styles() -> None:
    """Apply the compact evidence-ledger visual system."""

    st.markdown(
        """
        <style>
        :root {
          --ink: #14213d;
          --mist: #eef5f8;
          --signal: #e47b45;
          --verified: #2f7d6d;
          --slate: #52616b;
          --line: #c9d8df;
        }
        .stApp { background: var(--mist); color: var(--ink); }
        .block-container { max-width: 1180px; padding-top: 2.7rem; }
        .eyebrow {
          color: var(--verified);
          font: 700 0.75rem/1.2 monospace;
          letter-spacing: 0.12em;
        }
        .title {
          color: var(--ink);
          font-size: clamp(2.1rem, 6vw, 4.2rem);
          font-weight: 780;
          letter-spacing: -0.055em;
          line-height: 0.95;
          margin: 0.2rem 0 0.8rem;
        }
        .lede { color: var(--slate); font-size: 1.05rem; max-width: 48rem; }
        .proof-strip {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          border: 1px solid var(--line);
          background: #ffffff;
          margin: 2rem 0 1.8rem;
        }
        .proof-step {
          padding: 0.85rem 1rem;
          border-right: 1px solid var(--line);
          color: var(--slate);
          font-size: 0.85rem;
        }
        .proof-step:last-child { border-right: 0; color: var(--verified); font-weight: 700; }
        .proof-step b {
          display: block;
          color: var(--ink);
          font-size: 0.75rem;
          letter-spacing: 0.08em;
          margin-bottom: 0.25rem;
        }
        .callout {
          border-left: 4px solid var(--signal);
          background: #fffaf7;
          color: #5c4031;
          padding: 0.85rem 1rem;
          margin: 1rem 0 1.5rem;
        }
        @media (max-width: 640px) {
          .proof-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
          .proof-step:nth-child(2) { border-right: 0; }
          .proof-step { border-bottom: 1px solid var(--line); }
          .proof-step:nth-child(n+3) { border-bottom: 0; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    """Render the purpose and proof path before any model controls."""

    st.markdown('<p class="eyebrow">LOCAL EXPLANATION LAB</p>', unsafe_allow_html=True)
    st.markdown('<h1 class="title">Evidence, not a verdict.</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="lede">Explore how a local educational model weighs a German Credit '
        "dataset example. Choose the detail level, inspect the factors, and see only "
        "explanations that match the model evidence.</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="proof-strip">
          <div class="proof-step"><b>01 MODEL</b>Local risk estimate</div>
          <div class="proof-step"><b>02 EVIDENCE</b>TreeSHAP factors</div>
          <div class="proof-step"><b>03 EXPLANATION</b>Your chosen detail</div>
          <div class="proof-step"><b>04 VERIFIED</b>Claims checked</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="callout"><strong>Educational demonstration.</strong> This tool explains '
        "a historical benchmark model. It is not loan advice, a bank decision, or evidence of "
        "real-world causation.</div>",
        unsafe_allow_html=True,
    )


def collect_features() -> tuple[dict[str, str | int], str] | None:
    """Render one complete model-input form and return values after submission."""

    st.subheader("Applicant input")
    st.caption("Use the prepared example to see the complete local pipeline immediately.")
    with st.form("credit-risk-form"):
        use_demo = st.checkbox("Use the prepared demo applicant", value=True)
        level = st.radio(
            "Explanation detail",
            options=("novice", "intermediate", "expert"),
            horizontal=True,
            help="All levels use the same validated evidence; only the wording changes.",
        )
        values: dict[str, str | int] = {}
        input_columns = st.columns(2)
        for index, feature in enumerate(DEMO_APPLICANT):
            with input_columns[index % 2]:
                label = FEATURE_LABELS[feature]
                if feature in NUMERIC_FEATURES:
                    values[feature] = int(
                        st.number_input(label, min_value=0, value=int(DEMO_APPLICANT[feature]))
                    )
                else:
                    options = CATEGORICAL_OPTIONS[feature]
                    default = str(DEMO_APPLICANT[feature])
                    values[feature] = st.selectbox(
                        label,
                        options=options,
                        index=options.index(default),
                    )
        submitted = st.form_submit_button("Explain this model prediction", type="primary")

    if not submitted:
        return None
    return (dict(DEMO_APPLICANT) if use_demo else values), level


def request_explanation(features: dict[str, str | int], level: str) -> dict[str, object]:
    """Call the local FastAPI endpoint and surface clear connection failures."""

    try:
        response = httpx.post(
            f"{API_URL}/api/v1/explanations",
            json={"features": features, "level": level},
            timeout=30.0,
        )
        response.raise_for_status()
    except httpx.HTTPError as error:
        st.error(
            "The local API is unavailable. Start Uvicorn first, then try again. "
            f"Connection detail: {error}"
        )
        return {}
    return response.json()


def render_result(response: dict[str, object]) -> None:
    """Display prediction evidence and never render withheld explanation text."""

    if not response:
        return
    prediction = response["prediction"]
    assert isinstance(prediction, dict)
    risk_label = str(prediction["risk_label"]).replace("_", " ").title()
    probability = float(prediction["risk_probability"])
    result_column, status_column = st.columns((2, 1))
    with result_column:
        st.subheader("Model result")
        st.metric(
            "Educational model estimate",
            risk_label,
            f"{probability:.0%} higher-risk probability",
        )
    with status_column:
        st.subheader("Evidence check")
        fidelity = response["fidelity"]
        assert isinstance(fidelity, dict)
        if fidelity["passed"]:
            st.success("Verified against model evidence")
        else:
            st.warning("Explanation withheld because the evidence check did not pass.")

    evidence = response.get("evidence")
    if isinstance(evidence, dict):
        attributions = evidence.get("attributions")
        if isinstance(attributions, list) and attributions:
            chart_frame = pd.DataFrame(attributions)
            chart_frame["factor"] = chart_frame.apply(
                lambda row: (
                    f"{FEATURE_LABELS.get(row['feature'], row['feature'])}: {row['display_value']}"
                ),
                axis=1,
            )
            chart_frame["effect"] = chart_frame["direction"].map(
                {
                    "increases_risk": "Raises model risk",
                    "decreases_risk": "Lowers model risk",
                }
            )
            chart_frame = chart_frame.nlargest(8, "absolute_importance").sort_values("contribution")
            figure = px.bar(
                chart_frame,
                x="contribution",
                y="factor",
                color="effect",
                orientation="h",
                color_discrete_map={
                    "Raises model risk": "#e47b45",
                    "Lowers model risk": "#2f7d6d",
                },
                labels={"contribution": "Signed model contribution", "factor": ""},
            )
            figure.update_layout(
                title="Most influential model factors",
                legend_title_text="",
                plot_bgcolor="#ffffff",
                paper_bgcolor="#ffffff",
                font={"color": "#14213d"},
                margin={"l": 220, "r": 24, "t": 48, "b": 32},
            )
            st.plotly_chart(figure, use_container_width=True)

    explanation = response.get("explanation")
    if isinstance(explanation, dict) and response.get("explanation_status") == "verified":
        st.subheader("Verified explanation")
        st.write(explanation["text"])


def main() -> None:
    """Run the educational local explanation explorer."""

    st.set_page_config(page_title="Evidence Explorer", page_icon="◇", layout="wide")
    apply_styles()
    render_header()
    collected = collect_features()
    if collected is not None:
        features, level = collected
        with st.spinner("Running the local model and checking its evidence..."):
            render_result(request_explanation(features, level))


if __name__ == "__main__":
    main()
