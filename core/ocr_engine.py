"""EasyOCR Engine for road signs, warnings, and traffic boards."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

_OCR_READER: Optional[Any] = None
_OCR_STATUS: str = "Not loaded yet (lazy initialization)"

SAFETY_SIGN_RULES: List[Tuple[str, str, str]] = [
    ("ROAD WORK", "Construction / Road Work Zone", "Reduce speed, watch for workers and lane shifts."),
    ("WORK AHEAD", "Construction / Road Work Zone", "Prepare to merge or slow down ahead."),
    ("SPEED LIMIT", "Speed Restriction", "Obey posted speed limit to maintain safe stopping distance."),
    ("BRIDGE CLOSED", "Critical Route Closure", "Do not proceed; seek an alternate route immediately."),
    ("ROAD CLOSED", "Critical Route Closure", "Roadway is closed ahead; follow detour signs."),
    ("NO ENTRY", "Prohibited Access", "Do not enter this road or lane."),
    ("DIVERSION", "Traffic Detour", "Follow diversion signage for alternate routing."),
    ("FLOOD", "Waterlogging / Flood Warning", "Avoid deep standing water; risk of hydroplaning or stalling."),
    ("SLIPPERY", "Low Traction Warning", "Reduce speed and avoid sudden braking."),
    ("ACCIDENT", "Incident Ahead", "Slow down and watch for emergency responders."),
    ("DANGER", "General Hazard Warning", "Heightened hazard ahead; proceed with extreme caution."),
    ("STOP", "Mandatory Stop", "Come to a complete stop before proceeding."),
    ("SCHOOL", "Pedestrian / School Zone", "Slow down and watch for children crossing."),
]


def get_ocr_reader() -> Tuple[Optional[Any], str]:
    """Lazily initialize EasyOCR reader on CPU."""
    global _OCR_READER, _OCR_STATUS
    if _OCR_READER is not None:
        return _OCR_READER, _OCR_STATUS
    try:
        import easyocr

        _OCR_READER = easyocr.Reader(["en"], gpu=False, verbose=False)
        _OCR_STATUS = "Loaded: EasyOCR (English, CPU)"
        return _OCR_READER, _OCR_STATUS
    except Exception as exc:
        _OCR_STATUS = f"EasyOCR unavailable: {exc}"
        return None, _OCR_STATUS


def interpret_extracted_text(text: str) -> Dict[str, Any]:
    """Interpret extracted road sign text for safety keywords and warnings."""
    upper = text.upper()
    warnings: List[str] = []
    actions: List[str] = []
    for keyword, label, action in SAFETY_SIGN_RULES:
        if keyword in upper:
            warnings.append(f"{label} (matched '{keyword}')")
            actions.append(action)

    if not warnings:
        return {
            "detected_warnings": [],
            "interpretation": "No specific predefined road-safety keywords matched. Review extracted text manually.",
        }

    return {
        "detected_warnings": warnings,
        "interpretation": " | ".join(dict.fromkeys(actions)),
    }


def run_ocr(image: Image.Image) -> Dict[str, Any]:
    """Run EasyOCR on an uploaded image and return regions, text, and safety interpretation."""
    reader, status = get_ocr_reader()
    rgb = np.array(image.convert("RGB"))
    annotated = rgb.copy()

    if reader is None:
        return {
            "available": False,
            "status": status,
            "regions": [],
            "extracted_text": "",
            "mean_confidence": 0.0,
            "detected_warnings": [],
            "interpretation": "OCR engine is unavailable. No text was fabricated.",
            "annotated_rgb": annotated,
        }

    results = reader.readtext(rgb)
    regions: List[Dict[str, Any]] = []
    texts: List[str] = []
    confs: List[float] = []

    for bbox, text, conf in results:
        pts = np.array(bbox, dtype=np.int32)
        cv2.polylines(annotated, [pts], isClosed=True, color=(245, 158, 11), thickness=2)
        x, y = int(pts[0][0]), max(18, int(pts[0][1]) - 6)
        cv2.putText(
            annotated,
            f"{text} ({conf:.2f})",
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (245, 158, 11),
            2,
            cv2.LINE_AA,
        )
        regions.append(
            {
                "text": text,
                "confidence": round(float(conf), 3),
                "bbox": [[int(p[0]), int(p[1])] for p in bbox],
            }
        )
        texts.append(text)
        confs.append(float(conf))

    full_text = " ".join(texts).strip()
    mean_conf = round(float(np.mean(confs)), 3) if confs else 0.0
    interp = interpret_extracted_text(full_text)

    return {
        "available": True,
        "status": status,
        "regions": regions,
        "extracted_text": full_text,
        "mean_confidence": mean_conf,
        "detected_warnings": interp["detected_warnings"],
        "interpretation": interp["interpretation"],
        "annotated_rgb": annotated,
    }
