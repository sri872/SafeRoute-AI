"""Module 11 — Road Hazard Reporting."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from config import DEMO_LOCATIONS, HAZARD_TYPES, SEVERITY_LEVELS, UPLOAD_DIR
from core.risk_engine import calculate_risk_score
from database.database import add_hazard_report, delete_hazard_report, get_hazard_reports
from utils.helpers import render_page_header

render_page_header("Submit Road Hazard Report")

loc_map = {l["name"]: l for l in DEMO_LOCATIONS}

with st.form("hazard_report_form", clear_on_submit=True):
    c1, c2 = st.columns(2)
    with c1:
        hazard_type = st.selectbox("Hazard Type", HAZARD_TYPES)
        severity = st.selectbox("Severity", SEVERITY_LEVELS, index=1)
        loc_choice = st.selectbox("Location (Demo Corridor)", list(loc_map.keys()))
    with c2:
        use_custom_gps = st.checkbox("Override with Custom GPS Coordinates")
        custom_lat = st.number_input("Latitude", value=31.2554, format="%.5f")
        custom_lon = st.number_input("Longitude", value=75.7049, format="%.5f")
        photo = st.file_uploader("Optional Hazard Photo (JPG/PNG)", type=["jpg", "jpeg", "png"])

    description = st.text_area(
        "Short Description",
        placeholder="e.g. Deep pothole near university gate; vehicles are swerving.",
        height=90,
    )
    submitted = st.form_submit_button("Submit Hazard Report", type="primary")

if submitted:
    if not description.strip():
        st.error("Please provide a short hazard description before submitting.")
    else:
        loc_obj = loc_map[loc_choice]
        lat = custom_lat if use_custom_gps else loc_obj["lat"]
        lon = custom_lon if use_custom_gps else loc_obj["lon"]

        img_path_str = None
        if photo is not None:
            save_path = UPLOAD_DIR / photo.name
            save_path.write_bytes(photo.getbuffer())
            img_path_str = str(save_path)

        risk_score = calculate_risk_score(
            hazard_type=hazard_type,
            severity=severity,
            waterlogging=(hazard_type == "Waterlogging"),
            obstruction=(hazard_type == "Obstruction"),
        )
        rep_id = add_hazard_report(
            hazard_type=hazard_type,
            severity=severity,
            description=description.strip(),
            location_name=loc_choice,
            latitude=lat,
            longitude=lon,
            risk_score=risk_score,
            source="User Report",
            image_path=img_path_str,
            is_demo=False,
        )
        st.success(f"Report `{rep_id}` saved to SQLite! Computed Risk Score: **{risk_score}/100**. Dashboard, Map, and Analytics are now updated.")

st.divider()
st.subheader("Manage Existing Reports")
reports = get_hazard_reports()
if reports:
    df = pd.DataFrame(reports)
    st.dataframe(df[["id", "hazard_type", "severity", "location_name", "risk_score", "source", "timestamp"]], use_container_width=True)
    del_id = st.selectbox("Select Report ID to Delete", [r["id"] for r in reports])
    if st.button("Delete Selected Report"):
        if delete_hazard_report(del_id):
            st.warning(f"Deleted report `{del_id}`.")
            st.rerun()
else:
    st.info("No reports in database.")
