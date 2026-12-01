"""Module 5 — NLP Road Hazard Report Analyzer."""
from __future__ import annotations

import streamlit as st

from core.nlp_engine import analyze_hazard_report
from utils.helpers import render_page_header

render_page_header("NLP Road Hazard Report Analyzer")

PRESET_REPORTS = [
    "Custom Input...",
    "Deep potholes and water have accumulated near the bus stand.",
    "There is a large pothole near the university gate. Vehicles are swerving to avoid it.",
    "Fallen tree branches and debris are blocking the left lane near Chaheru Bridge.",
    "Minor road surface cracks observed on Hargobind Nagar street.",
]

preset = st.selectbox("Select Example Report or Write Custom", PRESET_REPORTS)
default_text = "" if preset == "Custom Input..." else preset
report_text = st.text_area("Natural-Language Hazard Report", value=default_text, height=110)

if st.button("Analyze Report (NLP)", type="primary"):
    res = analyze_hazard_report(report_text)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Detected Hazard(s)", " + ".join(res["hazards"]))
    c2.metric("Severity", res["severity"])
    c3.metric("Suggested Urgency", res["urgency"])
    c4.metric("Location Reference", res["location_reference"])

    st.write(f"**Road Condition:** {res['road_condition']}")
    st.write(f"**Risk Indicators:** {', '.join(res['risk_indicators']) or 'None matched'}")
    st.write(f"**Vehicle Indicators:** {', '.join(res['vehicle_indicators']) or 'None matched'}")
    st.success(f"**Recommended Action:** {res['recommended_action']}")

    with st.expander("Tokenization & Structured NLP Output"):
        st.json(res)
