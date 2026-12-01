"""Module 10 — Risk-Aware Safe Route Planner."""
from __future__ import annotations

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from config import DEMO_LOCATIONS
from core.route_engine import TRAVEL_MODE_SPEED_FACTOR, plan_routes
from database.database import add_route_analysis, get_hazard_reports
from utils.helpers import render_page_header
from utils.visualization import build_route_map

render_page_header("Risk-Aware Safe Route Planner")

st.markdown(
    '<div class="sr-demo-banner">🧭 <b>SIMULATED DEMO ROUTING:</b> Routes are calculated over demonstration road segments in the Phagwara/Jalandhar corridor using active SQLite hazard records. Not real-time turn-by-turn GPS navigation.</div>',
    unsafe_allow_html=True,
)

loc_names = [l["name"] for l in DEMO_LOCATIONS]
c1, c2, c3 = st.columns(3)
origin = c1.selectbox("Starting Location", loc_names, index=0)
destination = c2.selectbox("Destination", loc_names, index=min(9, len(loc_names) - 1))
travel_mode = c3.selectbox("Travel Mode", list(TRAVEL_MODE_SPEED_FACTOR.keys()))

if st.button("Compute Safest vs. Shortest Routes", type="primary"):
    hazards = get_hazard_reports()
    result = plan_routes(origin, destination, hazards, travel_mode=travel_mode)
    if "error" in result:
        st.error(result["error"])
    else:
        st.success(result["recommendation"])

        cols = st.columns(3)
        for col, key, badge in zip(
            cols,
            ["shortest", "fastest", "safest"],
            ["📏 Shortest Route", "⚡ Fastest Route", "🛡️ Safest Route (Recommended)"],
        ):
            r = result[key]
            with col:
                st.markdown(f"#### {badge}")
                st.metric("Distance", f"{r['distance_km']} km")
                st.metric("Est. Time", f"{r['estimated_time_min']} min")
                st.metric("Hazards on Route", r["hazard_count"])
                st.metric("Risk Score", f"{r['risk_score']} / 100")
                st.metric("Safety Rating", f"{r['safety_rating']} / 100")
                st.caption("Path: " + " → ".join(r["path"]))

        st.subheader("Interactive Route Comparison Map")
        rmap = build_route_map(result, hazards)
        st_folium(rmap, width=None, height=480, returned_objects=[])

        add_route_analysis(
            origin=origin,
            destination=destination,
            travel_mode=travel_mode,
            recommended_route=" → ".join(result["safest"]["path"]),
            shortest_distance_km=result["shortest"]["distance_km"],
            safest_distance_km=result["safest"]["distance_km"],
            shortest_risk_score=result["shortest"]["risk_score"],
            safest_risk_score=result["safest"]["risk_score"],
            explanation=result["recommendation"],
        )
