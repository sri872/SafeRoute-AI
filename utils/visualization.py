"""Plotly and Folium visualization helpers for SafeRoute AI."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import folium
import pandas as pd
import plotly.express as px

from config import SEVERITY_COLORS


def _folium_color(severity: str) -> str:
    return {
        "Low": "green",
        "Moderate": "beige",
        "High": "orange",
        "Critical": "red",
    }.get(severity, "blue")


def build_hazard_map(
    hazards: List[Dict[str, Any]],
    center: tuple = (31.255, 75.695),
    zoom_start: int = 11,
    fit_to_bounds: bool = True,
) -> folium.Map:
    """Build a Folium map displaying hazard markers with OpenStreetMap tiles and severity legend."""
    m = folium.Map(location=list(center), zoom_start=zoom_start, tiles="OpenStreetMap")

    coords: List[List[float]] = []
    for h in hazards:
        lat, lon = float(h["latitude"]), float(h["longitude"])
        coords.append([lat, lon])
        sev = h.get("severity", "Low")
        demo_tag = " [DEMO DATA]" if h.get("is_demo", 0) else ""
        popup_html = (
            f"<b>{h.get('hazard_type', 'Hazard')}{demo_tag}</b><br>"
            f"<b>Severity:</b> {sev}<br>"
            f"<b>Risk Score:</b> {h.get('risk_score', 0)}/100<br>"
            f"<b>Location:</b> {h.get('location_name', '')}<br>"
            f"<b>Source:</b> {h.get('source', '')}<br>"
            f"<b>Date:</b> {h.get('timestamp', '')}<br>"
            f"<b>Details:</b> {h.get('description', '')}"
        )
        folium.Marker(
            location=[lat, lon],
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=f"{h.get('hazard_type')} ({sev}) - {h.get('location_name')}",
            icon=folium.Icon(color=_folium_color(sev), icon="exclamation-triangle", prefix="fa"),
        ).add_to(m)

    if fit_to_bounds and len(coords) >= 2:
        m.fit_bounds(coords, padding=(25, 25))

    legend_html = """
    <div style="position: fixed; bottom: 24px; left: 24px; z-index: 9999;
                background: rgba(15, 23, 42, 0.92); color: #F1F5F9; padding: 10px 14px;
                border-radius: 8px; border: 1px solid #334155; font-size: 12px;">
        <b>Hazard Severity</b><br>
        <span style="color:#22C55E;">●</span> Low<br>
        <span style="color:#F59E0B;">●</span> Moderate<br>
        <span style="color:#F97316;">●</span> High<br>
        <span style="color:#EF4444;">●</span> Critical
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    return m


def build_route_map(
    route_result: Dict[str, Any],
    hazards: List[Dict[str, Any]],
) -> folium.Map:
    """Render Shortest, Fastest, and Safest routes alongside hazard markers on OpenStreetMap."""
    m = build_hazard_map(hazards, center=(31.265, 75.675), zoom_start=11, fit_to_bounds=False)

    styles = [
        ("shortest", "#EF4444", "5", "Shortest Route"),
        ("fastest", "#F59E0B", "4", "Fastest Route"),
        ("safest", "#22C55E", "7", "Safest Route (Recommended)"),
    ]
    route_coords: List[List[float]] = []
    for key, color, weight, label in styles:
        r = route_result.get(key)
        if not r or not r.get("coords"):
            continue
        route_coords.extend(r["coords"])
        folium.PolyLine(
            locations=r["coords"],
            color=color,
            weight=int(weight),
            opacity=0.85,
            tooltip=f"{label}: {r['distance_km']} km | Risk {r['risk_score']}/100",
        ).add_to(m)

    if len(route_coords) >= 2:
        m.fit_bounds(route_coords, padding=(30, 30))

    return m


def hazard_category_chart(df: pd.DataFrame):
    if df.empty:
        return None
    counts = df["hazard_type"].value_counts().reset_index()
    counts.columns = ["Hazard Type", "Count"]
    fig = px.bar(
        counts,
        x="Hazard Type",
        y="Count",
        color="Hazard Type",
        title="Hazards by Category",
        template="plotly_dark",
    )
    fig.update_layout(showlegend=False, paper_bgcolor="#131C31", plot_bgcolor="#0B1120")
    return fig


def hazard_severity_chart(df: pd.DataFrame):
    if df.empty:
        return None
    counts = df["severity"].value_counts().reset_index()
    counts.columns = ["Severity", "Count"]
    fig = px.pie(
        counts,
        names="Severity",
        values="Count",
        color="Severity",
        color_discrete_map=SEVERITY_COLORS,
        title="Severity Distribution",
        template="plotly_dark",
        hole=0.45,
    )
    fig.update_layout(paper_bgcolor="#131C31")
    return fig
