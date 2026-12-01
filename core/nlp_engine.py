"""Lightweight NLP Road Hazard Report Analyzer."""
from __future__ import annotations

import re
from typing import Any, Dict, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

HAZARD_LEXICON: Dict[str, List[str]] = {
    "Pothole": ["pothole", "potholes", "crater", "pit", "hole", "dip", "sunken"],
    "Waterlogging": ["water", "waterlogging", "flood", "flooded", "puddle", "submerged", "drainage", "rainwater"],
    "Accident": ["accident", "crash", "collision", "hit", "overturned", "injured", "pileup"],
    "Road Damage": ["crack", "cracks", "damaged", "broken", "eroded", "collapsed", "uneven", "asphalt"],
    "Debris": ["debris", "stones", "gravel", "glass", "branch", "tree", "trash", "mud", "sand"],
    "Obstruction": ["blocked", "obstruction", "barrier", "parked", "stalled", "fallen", "pole", "wire"],
    "Construction": ["construction", "roadwork", "digging", "excavation", "barricade", "diversion"],
    "Traffic Danger": ["swerving", "speeding", "blind", "signal", "jam", "congestion", "skidding"],
}

SEVERITY_KEYWORDS: Dict[str, List[str]] = {
    "Critical": ["fatal", "collapsed", "submerged", "impassable", "emergency", "closed", "severe", "huge", "deep"],
    "High": ["large", "swerving", "dangerous", "accident", "flooded", "blocked", "heavy", "badly", "risky"],
    "Moderate": ["moderate", "slow", "uneven", "rough", "puddle", "minor crash", "narrow", "caution"],
    "Low": ["small", "minor", "slight", "light", "edge", "patch"],
}

VEHICLE_KEYWORDS = [
    "car", "cars", "bike", "bikes", "motorcycle", "scooter", "two-wheeler",
    "bus", "truck", "auto", "vehicle", "vehicles", "swerving", "skid", "tyre",
]

RECOMMENDATIONS: Dict[str, str] = {
    "Critical": "Avoid this road section immediately, alert authorities, and reroute all traffic.",
    "High": "Avoid the affected road section if possible, reduce speed sharply, and report it for urgent repair.",
    "Moderate": "Proceed with caution, maintain safe following distance, and watch for sudden braking.",
    "Low": "Monitor road surface and log for routine municipal maintenance.",
}

# Precomputed TF-IDF category prototypes for hybrid lexical + TF-IDF matching
_CATEGORY_DOCS = [" ".join(words) for words in HAZARD_LEXICON.values()]
_CATEGORY_NAMES = list(HAZARD_LEXICON.keys())
_VECTORIZER = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
_CATEGORY_MATRIX = _VECTORIZER.fit_transform(_CATEGORY_DOCS)


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9'-]+", text.lower())


def _extract_location_reference(text: str) -> str:
    patterns = [
        r"(?:near|at|outside|beside|opposite|on|in front of|by)\s+([A-Za-z0-9\s\-]{3,40}?)(?:[.,;]|$)",
    ]
    for pat in patterns:
        match = re.search(pat, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return "Not explicitly specified"


def analyze_hazard_report(text: str) -> Dict[str, Any]:
    """Analyze a natural-language road hazard report using lightweight NLP + TF-IDF."""
    cleaned = text.strip()
    if not cleaned:
        return {
            "hazards": ["Other"],
            "primary_hazard": "Other",
            "severity": "Low",
            "urgency": "LOW",
            "location_reference": "Not specified",
            "risk_indicators": [],
            "vehicle_indicators": [],
            "road_condition": "Unknown",
            "recommended_action": "Provide a hazard description to analyze.",
            "tokens": [],
        }

    tokens = _tokenize(cleaned)
    token_set = set(tokens)

    # 1. Keyword + TF-IDF hazard category detection
    matched_hazards: List[str] = []
    risk_indicators: List[str] = []
    for category, kws in HAZARD_LEXICON.items():
        hits = [kw for kw in kws if kw in token_set or kw in cleaned.lower()]
        if hits:
            matched_hazards.append(category)
            risk_indicators.extend(hits)

    # TF-IDF similarity fallback/supplement
    query_vec = _VECTORIZER.transform([cleaned])
    sims = cosine_similarity(query_vec, _CATEGORY_MATRIX).flatten()
    best_idx = int(sims.argmax())
    if not matched_hazards and sims[best_idx] > 0.08:
        matched_hazards.append(_CATEGORY_NAMES[best_idx])
    if not matched_hazards:
        matched_hazards.append("Other")

    # 2. Severity & urgency analysis
    severity = "Low"
    for level in ("Critical", "High", "Moderate", "Low"):
        hits = [kw for kw in SEVERITY_KEYWORDS[level] if kw in cleaned.lower()]
        if hits:
            severity = level
            risk_indicators.extend(hits)
            break

    # Escalate severity if multiple hazards co-occur (e.g., Pothole + Waterlogging)
    if len(matched_hazards) >= 2 and severity in ("Low", "Moderate"):
        severity = "High"

    urgency_map = {"Critical": "IMMEDIATE", "High": "HIGH", "Moderate": "MODERATE", "Low": "ROUTINE"}
    vehicle_hits = [kw for kw in VEHICLE_KEYWORDS if kw in token_set]
    location_ref = _extract_location_reference(cleaned)

    road_condition = "Hazardous / Compromised" if severity in ("High", "Critical") else "Degraded / Caution Advised"

    return {
        "hazards": matched_hazards,
        "primary_hazard": matched_hazards[0],
        "severity": severity,
        "urgency": urgency_map[severity],
        "location_reference": location_ref,
        "risk_indicators": list(dict.fromkeys(risk_indicators)),
        "vehicle_indicators": vehicle_hits,
        "road_condition": road_condition,
        "recommended_action": RECOMMENDATIONS[severity],
        "tokens": tokens,
    }
