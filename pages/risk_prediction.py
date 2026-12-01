"""Module 6 — Machine Learning Road Risk Prediction."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from config import HAZARD_TYPES, SEVERITY_LEVELS
from core.ml_engine import MODEL_LABEL, predict_road_risk
from database.database import add_risk_prediction, get_risk_predictions
from utils.helpers import render_page_header

render_page_header("ML Road Risk Prediction (Scikit-learn Random Forest)")

st.markdown(
    f'<div class="sr-demo-banner">ℹ️ <b>{MODEL_LABEL}</b> — Trained on synthetic demonstration features. Compare ML prediction against the deterministic rule-based risk score below.</div>',
    unsafe_allow_html=True,
)

c1, c2, c3 = st.columns(3)
with c1:
    hazard_type = st.selectbox("Hazard Type", HAZARD_TYPES)
    severity = st.selectbox("Reported Severity", SEVERITY_LEVELS, index=2)
    report_count = st.slider("Number of Reports at Location", 1, 15, 3)
with c2:
    waterlogging = st.checkbox("Waterlogging Present", value=(hazard_type == "Waterlogging"))
    pothole = st.checkbox("Pothole Indicator", value=(hazard_type == "Pothole"))
    obstruction = st.checkbox("Obstruction Indicator", value=(hazard_type == "Obstruction"))
    accident_history = st.checkbox("Prior Accident History")
with c3:
    bad_weather = st.checkbox("Heavy Rain / Bad Weather")
    poor_visibility = st.checkbox("Poor Visibility / Night / Fog")
    road_condition_poor = st.checkbox("Poor Pavement Condition", value=True)

if st.button("Predict Road Risk (ML + Rule Comparison)", type="primary"):
    res = predict_road_risk(
        hazard_type=hazard_type,
        severity=severity,
        report_count=report_count,
        waterlogging=waterlogging,
        pothole=pothole,
        obstruction=obstruction,
        accident_history=accident_history,
        bad_weather=bad_weather,
        poor_visibility=poor_visibility,
        road_condition_poor=road_condition_poor,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("ML Prediction", res["predicted_level"])
    m2.metric("ML Class Confidence", f"{res['risk_probability'] * 100:.1f}%")
    m3.metric("ML Risk Score", f"{res['ml_risk_score']} / 100")
    m4.metric("Rule-Based Score", f"{res['rule_risk_score']} / 100 ({res['rule_level']})")

    st.info(res["explanation"])
    st.success(f"**Recommended Action:** {res['recommended_action']}")

    p_col, f_col = st.columns(2)
    with p_col:
        prob_df = pd.DataFrame(
            {"Risk Class": list(res["class_probabilities"].keys()), "Probability": list(res["class_probabilities"].values())}
        )
        fig_p = px.bar(prob_df, x="Risk Class", y="Probability", title="ML Class Probabilities", template="plotly_dark")
        fig_p.update_layout(paper_bgcolor="#131C31", plot_bgcolor="#0B1120")
        st.plotly_chart(fig_p, use_container_width=True)
    with f_col:
        imp_df = pd.DataFrame(
            {"Feature": list(res["feature_importances"].keys()), "Importance": list(res["feature_importances"].values())}
        ).sort_values("Importance", ascending=True)
        fig_f = px.bar(imp_df, x="Importance", y="Feature", orientation="h", title="Random Forest Feature Importance", template="plotly_dark")
        fig_f.update_layout(paper_bgcolor="#131C31", plot_bgcolor="#0B1120")
        st.plotly_chart(fig_f, use_container_width=True)

    add_risk_prediction(
        hazard_type=hazard_type,
        severity=severity,
        predicted_level=res["predicted_level"],
        risk_probability=res["risk_probability"],
        rule_risk_score=res["rule_risk_score"],
        features={"report_count": report_count, "waterlogging": waterlogging, "bad_weather": bad_weather},
        explanation=res["explanation"],
        model_label=res["model_label"],
    )

with st.expander("Recent ML Predictions (SQLite)"):
    preds = get_risk_predictions(limit=10)
    if preds:
        st.dataframe(pd.DataFrame(preds), use_container_width=True)
    else:
        st.info("No predictions logged yet.")
