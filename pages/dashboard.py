"""Module 1 — Transportation Safety Dashboard."""
from __future__ import annotations

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from config import DEMO_LOCATIONS
from database.database import get_hazard_reports
from utils.helpers import render_page_header
from utils.visualization import build_hazard_map, hazard_category_chart, hazard_severity_chart

render_page_header("Transportation Safety Dashboard")

reports = get_hazard_reports()
df = pd.DataFrame(reports)

if any(r.get("is_demo") == 1 for r in reports):
    st.markdown(
        '<div class="sr-demo-banner">⚠️ <b>SIMULATED DEMO DATA ACTIVE:</b> Demonstration locations in Punjab (Phagwara/Jalandhar) are simulated and do not represent live real-world hazards.</div>',
        unsafe_allow_html=True,
    )

total = len(df)
potholes = int((df["hazard_type"] == "Pothole").sum()) if total else 0
waterlogging = int((df["hazard_type"] == "Waterlogging").sum()) if total else 0
road_damage = int((df["hazard_type"] == "Road Damage").sum()) if total else 0
debris = int((df["hazard_type"] == "Debris").sum()) if total else 0
critical = int((df["severity"] == "Critical").sum()) if total else 0
high_risk_locs = int(df[df["severity"].isin(["High", "Critical"])]["location_name"].nunique()) if total else 0
safe_segments = max(0, len(DEMO_LOCATIONS) - high_risk_locs)
avg_risk = round(float(df["risk_score"].mean()), 1) if total else 0.0

r1 = st.columns(5)
r1[0].metric("Total Hazards", total)
r1[1].metric("Potholes", potholes)
r1[2].metric("Waterlogging", waterlogging)
r1[3].metric("Road Damage", road_damage)
r1[4].metric("Debris", debris)

r2 = st.columns(4)
r2[0].metric("Critical Hazards", critical)
r2[1].metric("High-Risk Locations", high_risk_locs)
r2[2].metric("Safe Road Segments", safe_segments)
r2[3].metric("Avg Road Risk Score", f"{avg_risk} / 100")

st.divider()

if total == 0:
    st.info("No hazard records in the database yet. Click **LOAD DEMO DATA** in the sidebar or submit a report in **Hazard Reporting**.")
else:
    c1, c2 = st.columns(2)
    with c1:
        fig1 = hazard_category_chart(df)
        if fig1:
            st.plotly_chart(fig1, use_container_width=True)
    with c2:
        fig2 = hazard_severity_chart(df)
        if fig2:
            st.plotly_chart(fig2, use_container_width=True)

    m_col, t_col = st.columns([1.2, 1.0])
    with m_col:
        st.subheader("Hazard Map Preview")
        fmap = build_hazard_map(reports, zoom_start=11)
        st_folium(fmap, width=None, height=360, returned_objects=[])
    with t_col:
        st.subheader("Recent Hazard Reports")
        cols = ["id", "hazard_type", "severity", "location_name", "risk_score", "source", "timestamp"]
        st.dataframe(df[cols].head(10), use_container_width=True, height=360)
