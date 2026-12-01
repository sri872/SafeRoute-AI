"""Module 9 — Interactive Road Hazard Map (Folium)."""
from __future__ import annotations

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from config import HAZARD_TYPES, SEVERITY_LEVELS
from database.database import get_hazard_reports
from utils.helpers import render_page_header
from utils.visualization import build_hazard_map

render_page_header("Interactive Hazard Map (Phagwara / Jalandhar Demo Corridor)")

st.markdown(
    '<div class="sr-demo-banner">⚠️ <b>DEMO DATA IS NOT REAL-TIME INFORMATION:</b> Simulated markers in Phagwara/Jalandhar, Punjab are for demonstration only and do not indicate live real-world hazards.</div>',
    unsafe_allow_html=True,
)

all_reports = get_hazard_reports()
sources = sorted(list({r["source"] for r in all_reports})) if all_reports else []

f1, f2, f3 = st.columns(3)
sel_type = f1.selectbox("Filter by Hazard Category", ["All"] + HAZARD_TYPES)
sel_sev = f2.selectbox("Filter by Severity", ["All"] + SEVERITY_LEVELS)
sel_src = f3.selectbox("Filter by Report Source", ["All"] + sources)

filtered = get_hazard_reports(hazard_type=sel_type, severity=sel_sev, source=sel_src)
st.caption(f"Showing **{len(filtered)}** hazard marker(s) from SQLite database.")

fmap = build_hazard_map(filtered)
st_folium(fmap, width=None, height=520, returned_objects=[])

if filtered:
    with st.expander("Filtered Hazard Records"):
        st.dataframe(pd.DataFrame(filtered), use_container_width=True)
