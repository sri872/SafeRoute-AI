"""SQLite database layer for SafeRoute AI."""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from config import DB_PATH, DEMO_LOCATIONS, SCHEMA_PATH


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _new_id(prefix: str = "SR") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8].upper()}"


@contextmanager
def get_connection(db_path: Path = DB_PATH):
    """Yield a SQLite connection with Row factory enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    """Initialize all tables from schema.sql and seed demo locations."""
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with get_connection(db_path) as conn:
        conn.executescript(schema_sql)
        for loc in DEMO_LOCATIONS:
            conn.execute(
                """
                INSERT OR IGNORE INTO locations (id, name, latitude, longitude, road_type, is_demo)
                VALUES (?, ?, ?, ?, ?, 1)
                """,
                (loc["id"], loc["name"], loc["lat"], loc["lon"], loc["road_type"]),
            )


# ---------------------------------------------------------------------------
# Hazard Reports CRUD
# ---------------------------------------------------------------------------

def add_hazard_report(
    hazard_type: str,
    severity: str,
    description: str,
    location_name: str,
    latitude: float,
    longitude: float,
    risk_score: float,
    source: str = "User Report",
    image_path: Optional[str] = None,
    is_demo: bool = False,
    timestamp: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> str:
    report_id = _new_id("HAZ")
    ts = timestamp or _now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO hazard_reports (
                id, hazard_type, severity, description, location_name,
                latitude, longitude, timestamp, image_path, source, risk_score, is_demo
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                report_id,
                hazard_type,
                severity,
                description,
                location_name,
                float(latitude),
                float(longitude),
                ts,
                image_path,
                source,
                float(risk_score),
                1 if is_demo else 0,
            ),
        )
    return report_id


def get_hazard_reports(
    hazard_type: Optional[str] = None,
    severity: Optional[str] = None,
    source: Optional[str] = None,
    include_demo: bool = True,
    db_path: Path = DB_PATH,
) -> List[Dict[str, Any]]:
    query = "SELECT * FROM hazard_reports WHERE 1=1"
    params: List[Any] = []
    if hazard_type and hazard_type != "All":
        query += " AND hazard_type = ?"
        params.append(hazard_type)
    if severity and severity != "All":
        query += " AND severity = ?"
        params.append(severity)
    if source and source != "All":
        query += " AND source = ?"
        params.append(source)
    if not include_demo:
        query += " AND is_demo = 0"
    query += " ORDER BY timestamp DESC"

    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def update_hazard_report(
    report_id: str,
    severity: Optional[str] = None,
    description: Optional[str] = None,
    risk_score: Optional[float] = None,
    db_path: Path = DB_PATH,
) -> bool:
    fields: List[str] = []
    params: List[Any] = []
    if severity is not None:
        fields.append("severity = ?")
        params.append(severity)
    if description is not None:
        fields.append("description = ?")
        params.append(description)
    if risk_score is not None:
        fields.append("risk_score = ?")
        params.append(float(risk_score))
    if not fields:
        return False
    params.append(report_id)
    with get_connection(db_path) as conn:
        cur = conn.execute(
            f"UPDATE hazard_reports SET {', '.join(fields)} WHERE id = ?",
            params,
        )
        return cur.rowcount > 0


def delete_hazard_report(report_id: str, db_path: Path = DB_PATH) -> bool:
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM hazard_reports WHERE id = ?", (report_id,))
        return cur.rowcount > 0


def clear_demo_reports(db_path: Path = DB_PATH) -> int:
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM hazard_reports WHERE is_demo = 1")
        return cur.rowcount


# ---------------------------------------------------------------------------
# Road Scans, OCR Results, Risk Predictions, Route Analyses
# ---------------------------------------------------------------------------

def add_road_scan(
    filename: str,
    risk_category: str,
    severity: str,
    confidence: float,
    analysis_source: str,
    detected_conditions: List[str],
    explanation: str,
    recommended_action: str,
    risk_score: float,
    image_path: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> str:
    scan_id = _new_id("SCN")
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO road_scans (
                id, filename, image_path, risk_category, severity, confidence,
                analysis_source, detected_conditions, explanation, recommended_action,
                risk_score, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                scan_id,
                filename,
                image_path,
                risk_category,
                severity,
                float(confidence),
                analysis_source,
                json.dumps(detected_conditions),
                explanation,
                recommended_action,
                float(risk_score),
                _now_iso(),
            ),
        )
    return scan_id


def get_road_scans(limit: int = 50, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM road_scans ORDER BY timestamp DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def add_ocr_result(
    filename: str,
    extracted_text: str,
    mean_confidence: float,
    detected_warnings: List[str],
    interpretation: str,
    db_path: Path = DB_PATH,
) -> str:
    ocr_id = _new_id("OCR")
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO ocr_results (
                id, filename, extracted_text, mean_confidence,
                detected_warnings, interpretation, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ocr_id,
                filename,
                extracted_text,
                float(mean_confidence),
                json.dumps(detected_warnings),
                interpretation,
                _now_iso(),
            ),
        )
    return ocr_id


def get_ocr_results(limit: int = 50, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM ocr_results ORDER BY timestamp DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def add_risk_prediction(
    hazard_type: str,
    severity: str,
    predicted_level: str,
    risk_probability: float,
    rule_risk_score: float,
    features: Dict[str, Any],
    explanation: str,
    model_label: str,
    db_path: Path = DB_PATH,
) -> str:
    pred_id = _new_id("MLR")
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO risk_predictions (
                id, hazard_type, severity, predicted_level, risk_probability,
                rule_risk_score, features_json, explanation, model_label, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pred_id,
                hazard_type,
                severity,
                predicted_level,
                float(risk_probability),
                float(rule_risk_score),
                json.dumps(features),
                explanation,
                model_label,
                _now_iso(),
            ),
        )
    return pred_id


def get_risk_predictions(limit: int = 50, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM risk_predictions ORDER BY timestamp DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def add_route_analysis(
    origin: str,
    destination: str,
    travel_mode: str,
    recommended_route: str,
    shortest_distance_km: float,
    safest_distance_km: float,
    shortest_risk_score: float,
    safest_risk_score: float,
    explanation: str,
    db_path: Path = DB_PATH,
) -> str:
    route_id = _new_id("RTE")
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO route_analyses (
                id, origin, destination, travel_mode, recommended_route,
                shortest_distance_km, safest_distance_km,
                shortest_risk_score, safest_risk_score, explanation, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                route_id,
                origin,
                destination,
                travel_mode,
                recommended_route,
                float(shortest_distance_km),
                float(safest_distance_km),
                float(shortest_risk_score),
                float(safest_risk_score),
                explanation,
                _now_iso(),
            ),
        )
    return route_id


def get_route_analyses(limit: int = 50, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM route_analyses ORDER BY timestamp DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def get_locations(db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM locations ORDER BY name ASC").fetchall()
    return [dict(r) for r in rows]


def export_hazards_csv(db_path: Path = DB_PATH) -> str:
    rows = get_hazard_reports(db_path=db_path)
    df = pd.DataFrame(rows)
    return df.to_csv(index=False)
