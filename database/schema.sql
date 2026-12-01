-- SafeRoute AI SQLite Schema

CREATE TABLE IF NOT EXISTS locations (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    latitude REAL NOT NULL,
    longitude REAL NOT NULL,
    road_type TEXT DEFAULT 'Urban Road',
    is_demo INTEGER DEFAULT 1,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS hazard_reports (
    id TEXT PRIMARY KEY,
    hazard_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    description TEXT NOT NULL,
    location_name TEXT NOT NULL,
    latitude REAL NOT NULL,
    longitude REAL NOT NULL,
    timestamp TEXT NOT NULL,
    image_path TEXT,
    source TEXT NOT NULL DEFAULT 'User Report',
    risk_score REAL NOT NULL DEFAULT 0.0,
    is_demo INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS road_scans (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    image_path TEXT,
    risk_category TEXT NOT NULL,
    severity TEXT NOT NULL,
    confidence REAL NOT NULL,
    analysis_source TEXT NOT NULL,
    detected_conditions TEXT NOT NULL,
    explanation TEXT NOT NULL,
    recommended_action TEXT NOT NULL,
    risk_score REAL NOT NULL,
    timestamp TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ocr_results (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    extracted_text TEXT NOT NULL,
    mean_confidence REAL NOT NULL,
    detected_warnings TEXT NOT NULL,
    interpretation TEXT NOT NULL,
    timestamp TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS risk_predictions (
    id TEXT PRIMARY KEY,
    hazard_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    predicted_level TEXT NOT NULL,
    risk_probability REAL NOT NULL,
    rule_risk_score REAL NOT NULL,
    features_json TEXT NOT NULL,
    explanation TEXT NOT NULL,
    model_label TEXT NOT NULL,
    timestamp TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS route_analyses (
    id TEXT PRIMARY KEY,
    origin TEXT NOT NULL,
    destination TEXT NOT NULL,
    travel_mode TEXT NOT NULL,
    recommended_route TEXT NOT NULL,
    shortest_distance_km REAL NOT NULL,
    safest_distance_km REAL NOT NULL,
    shortest_risk_score REAL NOT NULL,
    safest_risk_score REAL NOT NULL,
    explanation TEXT NOT NULL,
    timestamp TEXT NOT NULL
);
