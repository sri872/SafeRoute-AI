"""Rule-based road risk scoring engine for SafeRoute AI."""
from __future__ import annotations

from typing import Dict

HAZARD_BASE_WEIGHTS: Dict[str, float] = {
    "Pothole": 24.0,
    "Waterlogging": 28.0,
    "Road Damage": 25.0,
    "Debris": 20.0,
    "Accident": 35.0,
    "Obstruction": 26.0,
    "Construction": 18.0,
    "Other": 15.0,
}

SEVERITY_MULTIPLIERS: Dict[str, float] = {
    "Low": 1.0,
    "Moderate": 1.65,
    "High": 2.35,
    "Critical": 3.0,
}


def calculate_risk_score(
    hazard_type: str,
    severity: str,
    report_count: int = 1,
    waterlogging: bool = False,
    obstruction: bool = False,
    poor_visibility: bool = False,
) -> float:
    """Compute a bounded 0-100 rule-based risk score."""
    base = HAZARD_BASE_WEIGHTS.get(hazard_type, 15.0)
    mult = SEVERITY_MULTIPLIERS.get(severity, 1.0)
    score = base * mult
    score += min(max(report_count - 1, 0) * 3.5, 15.0)
    if waterlogging and hazard_type != "Waterlogging":
        score += 8.0
    if obstruction and hazard_type != "Obstruction":
        score += 7.0
    if poor_visibility:
        score += 6.0
    return round(min(max(score, 5.0), 100.0), 1)


def risk_score_to_category(score: float) -> str:
    """Map a numeric 0-100 risk score to a standard risk category."""
    if score >= 80:
        return "CRITICAL"
    if score >= 60:
        return "HIGH RISK"
    if score >= 35:
        return "MODERATE RISK"
    if score >= 15:
        return "LOW RISK"
    return "NORMAL"


def risk_score_to_severity(score: float) -> str:
    """Map a numeric 0-100 risk score to a severity label."""
    if score >= 80:
        return "Critical"
    if score >= 60:
        return "High"
    if score >= 35:
        return "Moderate"
    return "Low"
