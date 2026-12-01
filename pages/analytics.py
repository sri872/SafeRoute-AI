"""Module 12 — Transportation Safety Analytics & CSV Export."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from config import HAZARD_TYPES, SEVERITY_LEVELS
from database.database import export_hazards_csv, get_hazard_reports, get_route_analyses
from utils.helpers import render_page_header
from utils.visualization import hazard_category_chart, hazard_severity_chart

render_page_header("Safety Analytics & Data Export")

reports = get_hazard_reports()
df = pd.DataFrame(reports)

if df.empty:
    st.info("No hazard data available for analytics. Load demo data or submit a hazard report first.")
else:
    f1, f2 = st.columns(2)
    sel_types = f1.multiselect("Filter Hazard Categories", HAZARD_TYPES, default=HAZARD_TYPES)
    sel_sevs = f2.multiselect("Filter Severities", SEVERITY_LEVELS, default=SEVERITY_LEVELS)

    filtered = df[df["hazard_type"].isin(sel_types) & df["severity"].isin(sel_sevs)].copy()

    c1, c2 = st.columns(2)
    with c1:
        fig1 = hazard_category_chart(filtered)
        if fig1:
            st.plotly_chart(fig1, use_container_width=True)
    with c2:
        fig2 = hazard_severity_chart(filtered)
        if fig2:
            st.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        if not filtered.empty:
            loc_counts = filtered.groupby("location_name")["risk_score"].mean().reset_index().sort_values("risk_score", ascending=False).head(8)
            fig3 = px.bar(loc_counts, x="risk_score", y="location_name", orientation="h", title="High-Risk Locations (Avg Risk Score)", template="plotly_dark")
            fig3.update_layout(paper_bgcolor="#131C31", plot_bgcolor="#0B1120")
            st.plotly_chart(fig3, use_container_width=True)
    with c4:
        if not filtered.empty:
            src_counts = filtered["source"].value_counts().reset_index()
            src_counts.columns = ["Source", "Count"]
            fig4 = px.pie(src_counts, names="Source", values="Count", title="Reports by Source", template="plotly_dark")
            fig4.update_layout(paper_bgcolor="#131C31")
            st.plotly_chart(fig4, use_container_width=True)

    if not filtered.empty:
        filtered["date"] = pd.to_datetime(filtered["timestamp"]).dt.date
        trend = filtered.groupby("date").size().reset_index(name="Reports")
        fig_t = px.line(trend, x="date", y="Reports", markers=True, title="Hazard Report Trend", template="plotly_dark")
        fig_t.update_layout(paper_bgcolor="#131C31", plot_bgcolor="#0B1120")
        st.plotly_chart(fig_t, use_container_width=True)

    routes = get_route_analyses(limit=20)
    if routes:
        st.subheader("Recent Route Risk Comparisons")
        rdf = pd.DataFrame(routes)
        st.dataframe(rdf[["origin", "destination", "travel_mode", "shortest_risk_score", "safest_risk_score", "timestamp"]], use_container_width=True)

    st.divider()
    csv_data = export_hazards_csv()
    st.download_button(
        "Export All Hazard Records (CSV)",
        data=csv_data,
        file_name="saferoute_hazards_export.csv",
        mime="text/csv",
        type="primary",
    )
