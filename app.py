"""SafeRoute AI — Main Streamlit Application Entry Point."""
from __future__ import annotations

import streamlit as st

from config import APP_TITLE
from database.database import get_hazard_reports, init_db
from utils.helpers import inject_custom_css
from utils.sample_data import clear_all_demo_data, ensure_sample_images, load_demo_data

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize SQLite database and synthetic sample images once per session
init_db()
ensure_sample_images()
inject_custom_css()

with st.sidebar:
    st.markdown("## 🛡️ SAFEROUTE AI")
    st.caption("Road Hazard Detection & Risk-Aware Navigation")
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        if st.button("LOAD DEMO DATA", use_container_width=True, type="primary"):
            inserted = load_demo_data()
            if inserted > 0:
                st.success(f"Loaded {inserted} demo hazards.")
            else:
                st.info("Demo data already loaded.")
            st.rerun()
    with col2:
        if st.button("CLEAR DEMO DATA", use_container_width=True):
            removed = clear_all_demo_data()
            st.warning(f"Removed {removed} demo records.")
            st.rerun()

    reports = get_hazard_reports()
    demo_count = sum(1 for r in reports if r.get("is_demo") == 1)
    real_count = len(reports) - demo_count
    st.caption(f"DB Records: **{len(reports)}** total ({demo_count} demo, {real_count} user/scan)")
    st.divider()

pages = [
    st.Page("pages/dashboard.py", title="Dashboard", icon="📊", default=True),
    st.Page("pages/road_scanner.py", title="AI Road Scanner (CV & DL)", icon="📷"),
    st.Page("pages/ocr_reader.py", title="OCR Sign Reader", icon="🪧"),
    st.Page("pages/report_analyzer.py", title="NLP Report Analyzer", icon="💬"),
    st.Page("pages/risk_prediction.py", title="ML Risk Prediction", icon="🤖"),
    st.Page("pages/safety_assistant.py", title="Safety Assistant (RAG)", icon="📚"),
    st.Page("pages/hazard_map.py", title="Interactive Hazard Map", icon="🗺️"),
    st.Page("pages/route_planner.py", title="Safe Route Planner", icon="🧭"),
    st.Page("pages/hazard_reporting.py", title="Hazard Reporting", icon="🚨"),
    st.Page("pages/analytics.py", title="Analytics & Export", icon="📈"),
]

pg = st.navigation(pages)
pg.run()
