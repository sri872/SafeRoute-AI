"""Machine Learning Road Risk Prediction Engine (Scikit-learn Random Forest)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from config import HAZARD_TYPES, MODEL_DIR, SEVERITY_LEVELS
from core.risk_engine import calculate_risk_score, risk_score_to_category

MODEL_PATH = MODEL_DIR / "risk_rf_demo.joblib"
MODEL_LABEL = "DEMO MODEL — trained on synthetic demonstration data"

RISK_CLASSES = ["LOW RISK", "MODERATE RISK", "HIGH RISK", "CRITICAL RISK"]

FEATURE_NAMES = [
    "hazard_type_code",
    "severity_code",
    "report_count",
    "waterlogging",
    "pothole",
    "obstruction",
    "accident_history",
    "bad_weather",
    "poor_visibility",
    "road_condition_poor",
]


def _generate_synthetic_dataset(n_samples: int = 600, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a clearly synthetic demonstration dataset for road risk classification."""
    rng = np.random.default_rng(seed)
    X_rows: List[List[float]] = []
    y_rows: List[int] = []

    for _ in range(n_samples):
        h_code = int(rng.integers(0, len(HAZARD_TYPES)))
        s_code = int(rng.integers(0, len(SEVERITY_LEVELS)))
        rep_count = int(rng.integers(1, 12))
        water = int(rng.random() < 0.30)
        pothole = int(rng.random() < 0.35)
        obstruct = int(rng.random() < 0.25)
        acc_hist = int(rng.random() < 0.22)
        weather = int(rng.random() < 0.30)
        visibility = int(rng.random() < 0.28)
        road_poor = int(rng.random() < 0.45)

        # Synthetic target score with non-linear interactions
        latent = (
            s_code * 20.0
            + (h_code in (1, 4, 5)) * 10.0
            + min(rep_count * 2.2, 20.0)
            + water * 10.0
            + pothole * 7.0
            + obstruct * 9.0
            + acc_hist * 12.0
            + weather * 6.0
            + visibility * 8.0
            + road_poor * 7.0
            + rng.normal(0, 4.0)
        )
        if latent >= 82:
            cls = 3  # CRITICAL RISK
        elif latent >= 58:
            cls = 2  # HIGH RISK
        elif latent >= 34:
            cls = 1  # MODERATE RISK
        else:
            cls = 0  # LOW RISK

        X_rows.append([h_code, s_code, rep_count, water, pothole, obstruct, acc_hist, weather, visibility, road_poor])
        y_rows.append(cls)

    return np.array(X_rows, dtype=float), np.array(y_rows, dtype=int)


def train_and_save_demo_model(model_path: Path = MODEL_PATH) -> RandomForestClassifier:
    """Train the Random Forest demo model on synthetic data and persist it."""
    X, y = _generate_synthetic_dataset()
    clf = RandomForestClassifier(n_estimators=80, max_depth=8, random_state=42)
    clf.fit(X, y)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, model_path)
    return clf


def load_or_train_model(model_path: Path = MODEL_PATH) -> RandomForestClassifier:
    """Load saved demo model or train it if not yet present."""
    if model_path.exists():
        return joblib.load(model_path)
    return train_and_save_demo_model(model_path)


def predict_road_risk(
    hazard_type: str,
    severity: str,
    report_count: int = 1,
    waterlogging: bool = False,
    pothole: bool = False,
    obstruction: bool = False,
    accident_history: bool = False,
    bad_weather: bool = False,
    poor_visibility: bool = False,
    road_condition_poor: bool = False,
) -> Dict[str, Any]:
    """Predict road risk using the Random Forest demo model and compare with rule-based score."""
    clf = load_or_train_model()

    h_code = HAZARD_TYPES.index(hazard_type) if hazard_type in HAZARD_TYPES else len(HAZARD_TYPES) - 1
    s_code = SEVERITY_LEVELS.index(severity) if severity in SEVERITY_LEVELS else 0

    features = np.array(
        [[
            h_code,
            s_code,
            report_count,
            int(waterlogging),
            int(pothole or hazard_type == "Pothole"),
            int(obstruction or hazard_type == "Obstruction"),
            int(accident_history or hazard_type == "Accident"),
            int(bad_weather),
            int(poor_visibility),
            int(road_condition_poor),
        ]],
        dtype=float,
    )

    pred_idx = int(clf.predict(features)[0])
    probs = clf.predict_proba(features)[0]
    predicted_level = RISK_CLASSES[pred_idx]
    risk_probability = round(float(probs[pred_idx]), 3)

    # Weighted expected risk score from ML class probabilities
    class_centers = np.array([20.0, 48.0, 72.0, 92.0])
    ml_risk_score = round(float(np.dot(probs, class_centers)), 1)

    rule_score = calculate_risk_score(
        hazard_type=hazard_type,
        severity=severity,
        report_count=report_count,
        waterlogging=waterlogging,
        obstruction=obstruction,
        poor_visibility=poor_visibility,
    )
    rule_level = risk_score_to_category(rule_score)

    importances = {
        name: round(float(imp), 3)
        for name, imp in zip(FEATURE_NAMES, clf.feature_importances_)
    }

    actions = {
        "CRITICAL RISK": "Immediate detour recommended; high probability of severe hazard or accident.",
        "HIGH RISK": "Avoid if possible or reduce speed drastically with heightened vigilance.",
        "MODERATE RISK": "Proceed cautiously and monitor road surface and visibility.",
        "LOW RISK": "Normal travel with standard defensive driving.",
    }

    return {
        "predicted_level": predicted_level,
        "risk_probability": risk_probability,
        "ml_risk_score": ml_risk_score,
        "class_probabilities": {cls: round(float(p), 3) for cls, p in zip(RISK_CLASSES, probs)},
        "rule_risk_score": rule_score,
        "rule_level": rule_level,
        "feature_importances": importances,
        "model_label": MODEL_LABEL,
        "explanation": (
            f"Random Forest ({MODEL_LABEL}) predicted {predicted_level} "
            f"with {risk_probability * 100:.1f}% class confidence (ML score: {ml_risk_score}/100 vs. "
            f"rule-based score: {rule_score}/100 [{rule_level}])."
        ),
        "recommended_action": actions[predicted_level],
    }
