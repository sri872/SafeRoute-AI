"""Heuristic hazard classification for OpenCV road scan features."""
from __future__ import annotations

from typing import Any, Dict, List


RECOMMENDED_ACTIONS: Dict[str, str] = {
    "CRITICAL": "Avoid this road segment immediately, alert nearby drivers, and report to local municipal/highway authorities.",
    "HIGH RISK": "Slow down significantly, keep safe braking distance, and reroute if possible.",
    "MODERATE RISK": "Proceed with caution, watch for surface irregularities or standing water, and reduce speed.",
    "LOW RISK": "Road appears mostly passable; maintain normal defensive driving vigilance.",
    "NORMAL": "No significant surface anomalies detected by OpenCV heuristics. Continue standard safe driving.",
    "UNCERTAIN": "Image quality or visual signal is inconclusive. Capture a clearer daytime road-surface photo or inspect manually.",
}


def classify_cv_features(
    metrics: Dict[str, float],
    candidates: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Classify OpenCV-extracted road surface features into a risk category.

    Explicitly marks the output as OpenCV-based heuristic analysis (not a trained DL model).
    """
    brightness = metrics.get("brightness", 128.0)
    contrast = metrics.get("contrast", 40.0)
    sharpness = metrics.get("sharpness", 100.0)

    # Return UNCERTAIN if image is too dark, washed out, or extremely blurry
    if brightness < 25.0 or brightness > 240.0 or contrast < 10.0 or sharpness < 12.0:
        return {
            "risk_category": "UNCERTAIN",
            "severity": "Low",
            "confidence": 0.25,
            "risk_score": 30.0,
            "detected_conditions": ["Inconclusive Visual Signal"],
            "analysis_source": "OpenCV Heuristic Analysis (Image Quality Guard)",
            "explanation": (
                f"Image quality is insufficient for reliable OpenCV surface analysis "
                f"(brightness={brightness:.1f}, contrast={contrast:.1f}, sharpness={sharpness:.1f})."
            ),
            "recommended_action": RECOMMENDED_ACTIONS["UNCERTAIN"],
        }

    if not candidates:
        return {
            "risk_category": "NORMAL",
            "severity": "Low",
            "confidence": 0.68,
            "risk_score": 12.0,
            "detected_conditions": ["Clear Road Surface (Heuristic)"],
            "analysis_source": "OpenCV Heuristic Analysis (Contours + Texture + Color)",
            "explanation": "No prominent dark cavities, reflective water patches, or high-edge debris clusters detected.",
            "recommended_action": RECOMMENDED_ACTIONS["NORMAL"],
        }

    # Aggregate candidate scores
    total_area_ratio = sum(c["area_ratio"] for c in candidates)
    max_score = max(c["heuristic_score"] for c in candidates)
    condition_types = list(dict.fromkeys(c["condition"] for c in candidates))

    combined_risk = min(100.0, round(max_score * 0.65 + min(len(candidates) * 6.5, 25.0) + total_area_ratio * 120.0, 1))
    confidence = round(min(0.86, 0.48 + 0.06 * len(candidates) + min(total_area_ratio, 0.25)), 2)

    if combined_risk >= 80:
        risk_category, severity = "CRITICAL", "Critical"
    elif combined_risk >= 60:
        risk_category, severity = "HIGH RISK", "High"
    elif combined_risk >= 35:
        risk_category, severity = "MODERATE RISK", "Moderate"
    else:
        risk_category, severity = "LOW RISK", "Low"

    explanation = (
        f"OpenCV heuristic analysis detected {len(candidates)} candidate region(s) "
        f"({', '.join(condition_types)}) covering {total_area_ratio * 100:.1f}% of the frame. "
        f"Note: This is deterministic OpenCV contour/texture/color analysis, not a trained pothole neural network."
    )

    return {
        "risk_category": risk_category,
        "severity": severity,
        "confidence": confidence,
        "risk_score": combined_risk,
        "detected_conditions": condition_types,
        "analysis_source": "OpenCV Heuristic Analysis (Contours + Texture + Color)",
        "explanation": explanation,
        "recommended_action": RECOMMENDED_ACTIONS[risk_category],
    }
