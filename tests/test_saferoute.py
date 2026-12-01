"""Comprehensive pytest suite for SafeRoute AI."""
from __future__ import annotations

import numpy as np
from PIL import Image

from core.cv_engine import analyze_road_image
from core.dl_engine import run_demo_cnn_architecture
from core.ml_engine import MODEL_LABEL, predict_road_risk
from core.nlp_engine import analyze_hazard_report
from core.ocr_engine import interpret_extracted_text, run_ocr
from core.rag_engine import RAG_LABEL, query_safety_knowledge
from core.risk_engine import calculate_risk_score, risk_score_to_category
from core.route_engine import plan_routes
from database.database import (
    add_hazard_report,
    delete_hazard_report,
    export_hazards_csv,
    get_hazard_reports,
    init_db,
    update_hazard_report,
)
from utils.sample_data import clear_all_demo_data, ensure_sample_images, load_demo_data


def test_database_crud_and_csv_export(tmp_path):
    db_file = tmp_path / "test_saferoute.db"
    init_db(db_path=db_file)

    rep_id = add_hazard_report(
        hazard_type="Pothole",
        severity="High",
        description="Test pothole near gate",
        location_name="Phagwara Bus Stand (Demo)",
        latitude=31.2240,
        longitude=75.7708,
        risk_score=65.0,
        db_path=db_file,
    )
    rows = get_hazard_reports(db_path=db_file)
    assert len(rows) == 1
    assert rows[0]["id"] == rep_id

    updated = update_hazard_report(rep_id, severity="Critical", risk_score=88.0, db_path=db_file)
    assert updated is True
    rows_after = get_hazard_reports(db_path=db_file)
    assert rows_after[0]["severity"] == "Critical"
    assert rows_after[0]["risk_score"] == 88.0

    csv_text = export_hazards_csv(db_path=db_file)
    assert "Test pothole near gate" in csv_text

    deleted = delete_hazard_report(rep_id, db_path=db_file)
    assert deleted is True
    assert get_hazard_reports(db_path=db_file) == []


def test_demo_data_load_and_clear(tmp_path):
    db_file = tmp_path / "test_demo.db"
    init_db(db_path=db_file)

    inserted = load_demo_data(db_path=db_file)
    assert inserted >= 10
    assert load_demo_data(db_path=db_file) == 0  # Idempotent

    removed = clear_all_demo_data(db_path=db_file)
    assert removed == inserted
    assert get_hazard_reports(db_path=db_file) == []


def test_risk_score_calculation():
    low = calculate_risk_score("Other", "Low")
    crit = calculate_risk_score("Accident", "Critical", report_count=5, waterlogging=True)
    assert 5.0 <= low < crit <= 100.0
    assert risk_score_to_category(crit) == "CRITICAL"


def test_cv_image_processing_and_uncertain_guard(tmp_path):
    sample_paths = ensure_sample_images(out_dir=tmp_path / "imgs")
    pothole_img = Image.open(sample_paths["Demo Pothole Road"])
    res = analyze_road_image(pothole_img)
    assert res["risk_category"] in ("NORMAL", "LOW RISK", "MODERATE RISK", "HIGH RISK", "CRITICAL", "UNCERTAIN")
    assert "OpenCV" in res["analysis_source"]
    assert res["annotated_rgb"].shape[:2] == res["original_rgb"].shape[:2]

    # Blank black image must trigger UNCERTAIN
    black = Image.fromarray(np.zeros((200, 300, 3), dtype=np.uint8))
    res_black = analyze_road_image(black)
    assert res_black["risk_category"] == "UNCERTAIN"


def test_dl_demo_cnn_forward_pass(tmp_path):
    sample_paths = ensure_sample_images(out_dir=tmp_path / "imgs")
    img = Image.open(sample_paths["Demo Pothole Road"])
    out = run_demo_cnn_architecture(img)
    assert "UNTRAINED" in out["label"]
    assert len(out["raw_output"]) == 5


def test_ocr_interpretation_and_execution(tmp_path):
    interp = interpret_extracted_text("ROAD WORK AHEAD SPEED LIMIT 30 BRIDGE CLOSED")
    assert len(interp["detected_warnings"]) >= 3

    sample_paths = ensure_sample_images(out_dir=tmp_path / "imgs")
    sign_img = Image.open(sample_paths["Demo Road Sign (OCR)"])
    ocr_res = run_ocr(sign_img)
    assert "status" in ocr_res
    if ocr_res["available"]:
        assert "ROAD" in ocr_res["extracted_text"].upper() or "WORK" in ocr_res["extracted_text"].upper()


def test_nlp_hazard_extraction():
    res = analyze_hazard_report("Deep potholes and water have accumulated near the bus stand. Vehicles are swerving.")
    assert "Pothole" in res["hazards"]
    assert "Waterlogging" in res["hazards"]
    assert res["severity"] in ("High", "Critical")
    assert "bus stand" in res["location_reference"].lower()
    assert "vehicles" in res["vehicle_indicators"]


def test_ml_risk_prediction():
    res = predict_road_risk(
        hazard_type="Waterlogging",
        severity="High",
        report_count=4,
        waterlogging=True,
        bad_weather=True,
    )
    assert res["predicted_level"] in ("LOW RISK", "MODERATE RISK", "HIGH RISK", "CRITICAL RISK")
    assert res["model_label"] == MODEL_LABEL
    assert 0.0 <= res["risk_probability"] <= 1.0
    assert res["rule_risk_score"] > 0


def test_rag_retrieval():
    res = query_safety_knowledge("What should I do if the road is flooded?")
    assert res["label"] == RAG_LABEL
    assert len(res["retrieved"]) >= 1
    assert "water" in res["answer"].lower() or "flood" in res["answer"].lower()


def test_route_risk_and_selection(tmp_path):
    db_file = tmp_path / "test_route.db"
    init_db(db_path=db_file)
    load_demo_data(db_path=db_file)
    hazards = get_hazard_reports(db_path=db_file)

    res = plan_routes(
        "Phagwara Bus Stand (Demo)",
        "Jalandhar Bus Stand (Demo)",
        hazards,
        travel_mode="Two-Wheeler",
    )
    assert "error" not in res
    assert res["shortest"]["distance_km"] <= res["safest"]["distance_km"]
    assert res["safest"]["risk_score"] <= res["shortest"]["risk_score"] + 5.0


def test_maps_use_openstreetmap_and_render_overlays(tmp_path):
    from utils.visualization import build_hazard_map, build_route_map

    db_file = tmp_path / "test_maps.db"
    init_db(db_path=db_file)
    load_demo_data(db_path=db_file)
    hazards = get_hazard_reports(db_path=db_file)

    h_map = build_hazard_map(hazards)
    h_html = h_map.get_root().render()
    assert "openstreetmap.org" in h_html.lower()
    assert "cartodb" not in h_html.lower()
    assert "Hazard Severity" in h_html
    assert "[DEMO DATA]" in h_html
    assert "fitBounds" in h_html

    routes = plan_routes("Phagwara Bus Stand (Demo)", "Jalandhar Bus Stand (Demo)", hazards)
    r_map = build_route_map(routes, hazards)
    r_html = r_map.get_root().render()
    assert "openstreetmap.org" in r_html.lower()
    assert "cartodb" not in r_html.lower()
    assert "Safest Route (Recommended)" in r_html
    assert "fitBounds" in r_html
