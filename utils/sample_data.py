"""Demonstration data and synthetic sample image generator for SafeRoute AI."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from config import DEMO_LOCATIONS, SAMPLE_IMAGES_DIR
from core.risk_engine import calculate_risk_score
from database.database import add_hazard_report, clear_demo_reports, get_hazard_reports

DEMO_HAZARD_SEED: List[Dict[str, str]] = [
    {
        "loc_idx": 0,
        "hazard_type": "Pothole",
        "severity": "High",
        "description": "[DEMO] Deep pothole near Phagwara Bus Stand exit lane; two-wheelers swerving.",
        "source": "Demo Citizen Report",
        "days_ago": 0,
    },
    {
        "loc_idx": 1,
        "hazard_type": "Waterlogging",
        "severity": "Critical",
        "description": "[DEMO] Heavy rainwater accumulation on NH-44 service lane outside LPU Main Gate.",
        "source": "Demo Sensor / AI Scan",
        "days_ago": 0,
    },
    {
        "loc_idx": 2,
        "hazard_type": "Road Damage",
        "severity": "Moderate",
        "description": "[DEMO] Cracked and uneven asphalt surface along Law Gate stretch.",
        "source": "Demo Citizen Report",
        "days_ago": 1,
    },
    {
        "loc_idx": 3,
        "hazard_type": "Obstruction",
        "severity": "Critical",
        "description": "[DEMO] Stalled heavy truck partially blocking Phagwara Railway Station Chowk.",
        "source": "Demo Traffic Alert",
        "days_ago": 1,
    },
    {
        "loc_idx": 4,
        "hazard_type": "Debris",
        "severity": "Moderate",
        "description": "[DEMO] Loose construction gravel and broken concrete near Hargobind Nagar.",
        "source": "Demo Citizen Report",
        "days_ago": 2,
    },
    {
        "loc_idx": 5,
        "hazard_type": "Accident",
        "severity": "High",
        "description": "[DEMO] Minor multi-vehicle fender bender causing lane blockage at Rama Mandi Chowk.",
        "source": "Demo Traffic Alert",
        "days_ago": 2,
    },
    {
        "loc_idx": 6,
        "hazard_type": "Construction",
        "severity": "Moderate",
        "description": "[DEMO] Flyover maintenance diversion and barricades near PAP Chowk.",
        "source": "Demo Municipal Notice",
        "days_ago": 3,
    },
    {
        "loc_idx": 7,
        "hazard_type": "Pothole",
        "severity": "Low",
        "description": "[DEMO] Minor surface depression on Jalandhar Cantt Road shoulder.",
        "source": "Demo Citizen Report",
        "days_ago": 3,
    },
    {
        "loc_idx": 8,
        "hazard_type": "Waterlogging",
        "severity": "High",
        "description": "[DEMO] Blocked storm drain causing knee-deep puddles in Model Town.",
        "source": "Demo Citizen Report",
        "days_ago": 4,
    },
    {
        "loc_idx": 9,
        "hazard_type": "Debris",
        "severity": "Low",
        "description": "[DEMO] Fallen tree branches cleared to roadside near Jalandhar Bus Stand.",
        "source": "Demo Citizen Report",
        "days_ago": 5,
    },
    {
        "loc_idx": 10,
        "hazard_type": "Road Damage",
        "severity": "Low",
        "description": "[DEMO] Minor expansion joint wear on Chaheru Bridge NH-44.",
        "source": "Demo Inspection",
        "days_ago": 6,
    },
    {
        "loc_idx": 11,
        "hazard_type": "Obstruction",
        "severity": "High",
        "description": "[DEMO] Unmarked material dump narrowing Goraya Bypass Road.",
        "source": "Demo Citizen Report",
        "days_ago": 6,
    },
]


def load_demo_data(db_path=None) -> int:
    """Insert simulated demonstration hazards if not already present."""
    kwargs = {"db_path": db_path} if db_path else {}
    existing = get_hazard_reports(include_demo=True, **kwargs)
    if any(r["is_demo"] == 1 for r in existing):
        return 0

    now = datetime.now(timezone.utc)
    count = 0
    for item in DEMO_HAZARD_SEED:
        loc = DEMO_LOCATIONS[item["loc_idx"]]
        ts = (now - timedelta(days=item["days_ago"], hours=count)).strftime("%Y-%m-%d %H:%M:%S")
        risk = calculate_risk_score(
            hazard_type=item["hazard_type"],
            severity=item["severity"],
            report_count=2 if item["severity"] in ("High", "Critical") else 1,
            waterlogging=(item["hazard_type"] == "Waterlogging"),
            obstruction=(item["hazard_type"] == "Obstruction"),
        )
        add_hazard_report(
            hazard_type=item["hazard_type"],
            severity=item["severity"],
            description=item["description"],
            location_name=loc["name"],
            latitude=loc["lat"],
            longitude=loc["lon"],
            risk_score=risk,
            source=item["source"],
            is_demo=True,
            timestamp=ts,
            **kwargs,
        )
        count += 1
    return count


def clear_all_demo_data(db_path=None) -> int:
    """Remove all demonstration hazard reports from SQLite."""
    kwargs = {"db_path": db_path} if db_path else {}
    return clear_demo_reports(**kwargs)


def ensure_sample_images(out_dir: Path = SAMPLE_IMAGES_DIR) -> Dict[str, Path]:
    """Generate synthetic demonstration road & sign images for instant testing."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    # 1. Synthetic pothole road scene
    pothole_path = out_dir / "demo_pothole_road.png"
    if not pothole_path.exists():
        img = np.full((360, 640, 3), (85, 88, 92), dtype=np.uint8)
        noise = np.random.default_rng(7).integers(-12, 13, img.shape, dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        cv2.line(img, (315, 0), (315, 360), (220, 220, 220), 4)
        cv2.ellipse(img, (230, 240), (72, 42), 10, 0, 360, (24, 24, 26), -1)
        cv2.ellipse(img, (230, 240), (76, 46), 10, 0, 360, (55, 55, 58), 3)
        cv2.ellipse(img, (440, 270), (48, 28), -15, 0, 360, (28, 28, 30), -1)
        cv2.imwrite(str(pothole_path), img)
    paths["Demo Pothole Road"] = pothole_path

    # 2. Synthetic waterlogged road scene
    water_path = out_dir / "demo_waterlogged_road.png"
    if not water_path.exists():
        img = np.full((360, 640, 3), (95, 98, 102), dtype=np.uint8)
        cv2.ellipse(img, (320, 245), (210, 75), 0, 0, 360, (185, 175, 165), -1)
        cv2.ellipse(img, (320, 245), (170, 50), 0, 0, 360, (205, 195, 185), -1)
        cv2.imwrite(str(water_path), img)
    paths["Demo Waterlogged Road"] = water_path

    # 3. Synthetic road warning sign for OCR
    sign_path = out_dir / "demo_road_work_sign.png"
    if not sign_path.exists():
        img = np.full((320, 560, 3), (30, 41, 59), dtype=np.uint8)
        cv2.rectangle(img, (50, 40), (510, 280), (0, 165, 255), -1)
        cv2.rectangle(img, (58, 48), (502, 272), (15, 23, 42), 5)
        cv2.putText(img, "ROAD WORK AHEAD", (85, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (15, 23, 42), 4)
        cv2.putText(img, "SPEED LIMIT 30", (125, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (15, 23, 42), 3)
        cv2.putText(img, "DIVERSION", (185, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 180), 3)
        cv2.imwrite(str(sign_path), img)
    paths["Demo Road Sign (OCR)"] = sign_path

    return paths
