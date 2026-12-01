"""Central configuration for SafeRoute AI."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SAMPLE_IMAGES_DIR = DATA_DIR / "sample_images"
DEMO_DATA_DIR = DATA_DIR / "demo_data"
KNOWLEDGE_BASE_DIR = DATA_DIR / "knowledge_base"
UPLOAD_DIR = DATA_DIR / "uploads"
MODEL_DIR = DATA_DIR / "models"
DB_PATH = BASE_DIR / "database" / "saferoute.db"
SCHEMA_PATH = BASE_DIR / "database" / "schema.sql"

for _d in (DATA_DIR, SAMPLE_IMAGES_DIR, DEMO_DATA_DIR, KNOWLEDGE_BASE_DIR, UPLOAD_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

APP_TITLE = "SAFEROUTE AI"
APP_SUBTITLE = "INTELLIGENT ROAD HAZARD DETECTION & RISK-AWARE NAVIGATION"

HAZARD_TYPES = [
    "Pothole",
    "Waterlogging",
    "Road Damage",
    "Debris",
    "Accident",
    "Obstruction",
    "Construction",
    "Other",
]

SEVERITY_LEVELS = ["Low", "Moderate", "High", "Critical"]

SEVERITY_COLORS = {
    "Low": "#22C55E",       # Road safety green
    "Moderate": "#F59E0B",  # Amber warning
    "High": "#F97316",      # Orange hazard
    "Critical": "#EF4444",  # Red critical
}

FOLIUM_MARKER_COLORS = {
    "Low": "green",
    "Moderate": "orange",   # Folium supports beige/orange/lightred/red; we also style custom icons
    "High": "orange",
    "Critical": "red",
}

RISK_CATEGORIES = [
    "NORMAL",
    "LOW RISK",
    "MODERATE RISK",
    "HIGH RISK",
    "CRITICAL",
    "UNCERTAIN",
]

# Demonstration locations in Punjab, India (Phagwara / Jalandhar corridor)
# Clearly marked as SIMULATED / DEMO DATA — NOT real-time hazard data.
DEMO_LOCATIONS = [
    {"id": "LOC-01", "name": "Phagwara Bus Stand (Demo)", "lat": 31.2240, "lon": 75.7708, "road_type": "Urban Arterial"},
    {"id": "LOC-02", "name": "LPU Main Gate / NH-44 (Demo)", "lat": 31.2554, "lon": 75.7049, "road_type": "National Highway"},
    {"id": "LOC-03", "name": "Law Gate Phagwara (Demo)", "lat": 31.2485, "lon": 75.7130, "road_type": "Service Road"},
    {"id": "LOC-04", "name": "Phagwara Railway Station Chowk (Demo)", "lat": 31.2192, "lon": 75.7685, "road_type": "Urban Junction"},
    {"id": "LOC-05", "name": "Hargobind Nagar Main Road (Demo)", "lat": 31.2298, "lon": 75.7615, "road_type": "Urban Street"},
    {"id": "LOC-06", "name": "Rama Mandi Chowk Jalandhar (Demo)", "lat": 31.2927, "lon": 75.6295, "road_type": "Highway Junction"},
    {"id": "LOC-07", "name": "PAP Chowk Jalandhar (Demo)", "lat": 31.3095, "lon": 75.6112, "road_type": "Highway Junction"},
    {"id": "LOC-08", "name": "Jalandhar Cantt Road (Demo)", "lat": 31.2810, "lon": 75.6420, "road_type": "Urban Arterial"},
    {"id": "LOC-09", "name": "Model Town Jalandhar (Demo)", "lat": 31.3075, "lon": 75.5762, "road_type": "Urban Street"},
    {"id": "LOC-10", "name": "Jalandhar Bus Stand (Demo)", "lat": 31.3186, "lon": 75.5868, "road_type": "Urban Arterial"},
    {"id": "LOC-11", "name": "Chaheru Bridge NH-44 (Demo)", "lat": 31.2422, "lon": 75.7305, "road_type": "National Highway"},
    {"id": "LOC-12", "name": "Goraya Bypass Road (Demo)", "lat": 31.1325, "lon": 75.7712, "road_type": "Bypass Road"},
]
