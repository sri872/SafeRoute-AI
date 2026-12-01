"""Risk-Aware Safe Route Planner using NetworkX and SQLite Hazard Data."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import networkx as nx

from config import DEMO_LOCATIONS

# Simulated road segments connecting Phagwara & Jalandhar demonstration locations.
# (node_a, node_b, distance_km, speed_kmh, road_name)
DEMO_ROAD_SEGMENTS: List[Tuple[str, str, float, float, str]] = [
    ("Phagwara Bus Stand (Demo)", "Phagwara Railway Station Chowk (Demo)", 1.2, 32.0, "Station Road"),
    ("Phagwara Bus Stand (Demo)", "Hargobind Nagar Main Road (Demo)", 1.6, 35.0, "Hargobind Nagar Link"),
    ("Phagwara Bus Stand (Demo)", "Chaheru Bridge NH-44 (Demo)", 4.6, 58.0, "NH-44 Phagwara-Chaheru"),
    ("Phagwara Bus Stand (Demo)", "Goraya Bypass Road (Demo)", 10.5, 62.0, "NH-44 South"),
    ("Phagwara Railway Station Chowk (Demo)", "Hargobind Nagar Main Road (Demo)", 1.4, 30.0, "Banga Road"),
    ("Hargobind Nagar Main Road (Demo)", "Law Gate Phagwara (Demo)", 5.1, 45.0, "Law Gate Connector"),
    ("Chaheru Bridge NH-44 (Demo)", "Law Gate Phagwara (Demo)", 2.2, 42.0, "Chaheru Service Road"),
    ("Chaheru Bridge NH-44 (Demo)", "LPU Main Gate / NH-44 (Demo)", 3.1, 60.0, "NH-44 Expressway"),
    ("Law Gate Phagwara (Demo)", "LPU Main Gate / NH-44 (Demo)", 1.5, 38.0, "LPU Approach Road"),
    ("LPU Main Gate / NH-44 (Demo)", "Rama Mandi Chowk Jalandhar (Demo)", 8.8, 62.0, "NH-44 Jalandhar Stretch"),
    ("Law Gate Phagwara (Demo)", "Jalandhar Cantt Road (Demo)", 9.4, 46.0, "Cantt Interior Bypass"),
    ("Rama Mandi Chowk Jalandhar (Demo)", "Jalandhar Cantt Road (Demo)", 2.6, 40.0, "Cantt Link Road"),
    ("Rama Mandi Chowk Jalandhar (Demo)", "PAP Chowk Jalandhar (Demo)", 2.9, 50.0, "NH-44 PAP Approach"),
    ("Jalandhar Cantt Road (Demo)", "Model Town Jalandhar (Demo)", 6.8, 42.0, "Cantt-Model Town Road"),
    ("PAP Chowk Jalandhar (Demo)", "Jalandhar Bus Stand (Demo)", 3.1, 38.0, "GT Road Jalandhar"),
    ("Model Town Jalandhar (Demo)", "Jalandhar Bus Stand (Demo)", 2.1, 34.0, "Model Town Market Road"),
    ("PAP Chowk Jalandhar (Demo)", "Model Town Jalandhar (Demo)", 4.0, 40.0, "Garha Road"),
]

TRAVEL_MODE_SPEED_FACTOR: Dict[str, float] = {
    "Car / Four-Wheeler": 1.0,
    "Two-Wheeler": 0.90,
    "Heavy Vehicle / Bus": 0.78,
    "Emergency / Ambulance": 1.15,
}

TWO_WHEELER_RISK_FACTOR: Dict[str, float] = {
    "Car / Four-Wheeler": 1.0,
    "Two-Wheeler": 1.35,  # Potholes & waterlogging are more dangerous for two-wheelers
    "Heavy Vehicle / Bus": 1.10,
    "Emergency / Ambulance": 1.05,
}


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _hazard_penalty_for_segment(
    u_coords: Tuple[float, float],
    v_coords: Tuple[float, float],
    hazards: List[Dict[str, Any]],
    mode: str,
) -> Tuple[float, int, List[Dict[str, Any]]]:
    """Associate nearby hazards (within ~2.2 km of segment midpoint or endpoints) to a road segment."""
    mid_lat = (u_coords[0] + v_coords[0]) / 2.0
    mid_lon = (u_coords[1] + v_coords[1]) / 2.0
    mode_mult = TWO_WHEELER_RISK_FACTOR.get(mode, 1.0)

    matched: List[Dict[str, Any]] = []
    penalty = 0.0
    for h in hazards:
        hlat, hlon = float(h["latitude"]), float(h["longitude"])
        d_mid = _haversine_km(mid_lat, mid_lon, hlat, hlon)
        d_u = _haversine_km(u_coords[0], u_coords[1], hlat, hlon)
        d_v = _haversine_km(v_coords[0], v_coords[1], hlat, hlon)
        if min(d_mid, d_u, d_v) <= 2.0:
            matched.append(h)
            sev = h.get("severity", "Low")
            sev_weight = {"Low": 1.2, "Moderate": 3.5, "High": 7.5, "Critical": 14.0}.get(sev, 2.0)
            htype = h.get("hazard_type", "Other")
            type_bonus = 1.25 if htype in ("Waterlogging", "Accident", "Obstruction", "Pothole") else 1.0
            penalty += sev_weight * type_bonus * mode_mult

    return round(penalty, 2), len(matched), matched


def build_road_graph(hazards: List[Dict[str, Any]], travel_mode: str = "Car / Four-Wheeler") -> nx.Graph:
    """Build a NetworkX graph with distance, travel time, and hazard risk costs."""
    loc_map = {loc["name"]: loc for loc in DEMO_LOCATIONS}
    g = nx.Graph()
    for loc in DEMO_LOCATIONS:
        g.add_node(loc["name"], lat=loc["lat"], lon=loc["lon"], road_type=loc["road_type"])

    speed_factor = TRAVEL_MODE_SPEED_FACTOR.get(travel_mode, 1.0)
    for u, v, dist_km, base_speed, road_name in DEMO_ROAD_SEGMENTS:
        u_loc, v_loc = loc_map[u], loc_map[v]
        penalty, h_count, matched_hazards = _hazard_penalty_for_segment(
            (u_loc["lat"], u_loc["lon"]),
            (v_loc["lat"], v_loc["lon"]),
            hazards,
            travel_mode,
        )
        eff_speed = max(15.0, base_speed * speed_factor - min(h_count * 3.5, 18.0))
        time_min = (dist_km / eff_speed) * 60.0
        # ROUTE COST = DISTANCE COST + RISK PENALTY
        safety_cost = dist_km * 1.0 + penalty * 1.8

        g.add_edge(
            u,
            v,
            road_name=road_name,
            distance_km=dist_km,
            time_min=round(time_min, 1),
            risk_penalty=penalty,
            hazard_count=h_count,
            hazards=matched_hazards,
            safety_cost=round(safety_cost, 2),
        )
    return g


def _summarize_path(g: nx.Graph, path: List[str], label: str) -> Dict[str, Any]:
    total_dist = 0.0
    total_time = 0.0
    seen_hazard_ids = set()
    hazards_on_route: List[Dict[str, Any]] = []
    road_names: List[str] = []

    for i in range(len(path) - 1):
        edge = g[path[i]][path[i + 1]]
        total_dist += edge["distance_km"]
        total_time += edge["time_min"]
        road_names.append(edge["road_name"])
        for h in edge["hazards"]:
            if h["id"] not in seen_hazard_ids:
                seen_hazard_ids.add(h["id"])
                hazards_on_route.append(h)

    if hazards_on_route:
        avg_h_risk = sum(float(h.get("risk_score", 30.0)) for h in hazards_on_route) / len(hazards_on_route)
        route_risk_score = min(100.0, round(avg_h_risk * 0.65 + len(hazards_on_route) * 8.5, 1))
    else:
        route_risk_score = 8.0

    safety_rating = max(5.0, round(100.0 - route_risk_score, 1))
    coords = [[g.nodes[n]["lat"], g.nodes[n]["lon"]] for n in path]

    return {
        "route_type": label,
        "path": path,
        "road_names": road_names,
        "coords": coords,
        "distance_km": round(total_dist, 2),
        "estimated_time_min": round(total_time, 1),
        "hazard_count": len(hazards_on_route),
        "hazards": hazards_on_route,
        "risk_score": route_risk_score,
        "safety_rating": safety_rating,
    }


def plan_routes(
    origin: str,
    destination: str,
    hazards: List[Dict[str, Any]],
    travel_mode: str = "Car / Four-Wheeler",
) -> Dict[str, Any]:
    """Compute Shortest, Fastest, and Safest routes between two demo locations."""
    if origin == destination:
        return {"error": "Origin and destination must be different locations."}

    g = build_road_graph(hazards, travel_mode=travel_mode)
    shortest_path = nx.shortest_path(g, origin, destination, weight="distance_km")
    fastest_path = nx.shortest_path(g, origin, destination, weight="time_min")
    safest_path = nx.shortest_path(g, origin, destination, weight="safety_cost")

    shortest = _summarize_path(g, shortest_path, "Shortest Route")
    fastest = _summarize_path(g, fastest_path, "Fastest Route")
    safest = _summarize_path(g, safest_path, "Safest Route")

    risk_reduction = round(shortest["risk_score"] - safest["risk_score"], 1)
    extra_km = round(safest["distance_km"] - shortest["distance_km"], 2)

    if safest["path"] == shortest["path"]:
        recommendation_reason = (
            f"The Safest Route matches the Shortest Route ({safest['distance_km']} km) with "
            f"a risk score of {safest['risk_score']}/100 and {safest['hazard_count']} nearby hazard(s)."
        )
    else:
        recommendation_reason = (
            f"RECOMMENDED SAFEST ROUTE reduces route risk by {max(0.0, risk_reduction)} points "
            f"(Risk {safest['risk_score']}/100 vs. {shortest['risk_score']}/100 on shortest) "
            f"by avoiding {max(0, shortest['hazard_count'] - safest['hazard_count'])} hazard(s), "
            f"adding only {extra_km:+.2f} km."
        )

    return {
        "origin": origin,
        "destination": destination,
        "travel_mode": travel_mode,
        "shortest": shortest,
        "fastest": fastest,
        "safest": safest,
        "recommendation": recommendation_reason,
        "simulation_notice": (
            "SIMULATED DEMO ROUTING — Computed over demonstration road segments in the Phagwara/Jalandhar "
            "corridor using SQLite hazard records. Not real-time turn-by-turn GPS navigation."
        ),
    }
