"""OpenCV Computer Vision Road Scanner Engine."""
from __future__ import annotations

from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image

from core.hazard_classifier import classify_cv_features
from core.image_preprocessor import bgr_to_rgb, pil_to_bgr, preprocess_road_image


def analyze_road_image(image: Image.Image) -> Dict[str, Any]:
    """Run OpenCV preprocessing, region/contour/texture/color analysis, and annotation."""
    bgr = pil_to_bgr(image)
    resized, maps, metrics = preprocess_road_image(bgr)
    h, w = resized.shape[:2]
    frame_area = float(h * w)

    gray = maps["gray"]
    edges = maps["edges"]
    hsv = maps["hsv"]

    # Focus primarily on lower 70% of frame (typical road surface region)
    road_mask = np.zeros((h, w), dtype=np.uint8)
    road_mask[int(h * 0.25):, :] = 255

    # 1. Dark depression / pothole candidate mask (low intensity + high local edge density)
    dark_thresh = max(30, int(np.percentile(gray, 22)))
    dark_mask = cv2.inRange(gray, 0, dark_thresh)
    dark_mask = cv2.bitwise_and(dark_mask, road_mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    dark_clean = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, kernel)

    # 2. Waterlogging / reflective puddle mask (low saturation, medium-high value or smooth texture)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    water_mask = ((sat < 45) & (val > 135) & (val < 235)).astype(np.uint8) * 255
    water_mask = cv2.bitwise_and(water_mask, road_mask)
    water_clean = cv2.morphologyEx(water_mask, cv2.MORPH_OPEN, kernel)

    # 3. Edge-dense rough road damage / debris mask
    dilated_edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=1)
    damage_mask = cv2.bitwise_and(dilated_edges, road_mask)

    candidates: List[Dict[str, Any]] = []
    annotated = resized.copy()

    def _extract_candidates(mask: np.ndarray, condition: str, color_bgr: tuple, min_area: float, max_area: float, base_score: float):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            roi_edges = edges[y : y + bh, x : x + bw]
            edge_density = float(np.mean(roi_edges > 0))
            roi_gray = gray[y : y + bh, x : x + bw]
            texture_std = float(np.std(roi_gray))

            # Filter out flat shadows with no texture/edge signal for pothole candidates
            if condition == "Pothole Candidate" and edge_density < 0.03 and texture_std < 8.0:
                continue

            area_ratio = area / frame_area
            h_score = min(95.0, base_score + area_ratio * 180.0 + edge_density * 45.0)
            candidates.append(
                {
                    "condition": condition,
                    "bbox": [int(x), int(y), int(bw), int(bh)],
                    "area_ratio": round(area_ratio, 4),
                    "edge_density": round(edge_density, 3),
                    "texture_std": round(texture_std, 2),
                    "heuristic_score": round(h_score, 1),
                }
            )
            cv2.rectangle(annotated, (x, y), (x + bw, y + bh), color_bgr, 2)
            label = f"{condition} ({h_score:.0f})"
            cv2.putText(
                annotated,
                label,
                (x, max(16, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color_bgr,
                1,
                cv2.LINE_AA,
            )

    _extract_candidates(dark_clean, "Pothole Candidate", (0, 69, 255), frame_area * 0.004, frame_area * 0.25, 52.0)
    _extract_candidates(water_clean, "Waterlogging Candidate", (255, 180, 0), frame_area * 0.012, frame_area * 0.40, 48.0)
    _extract_candidates(damage_mask, "Road Damage / Debris Candidate", (0, 215, 255), frame_area * 0.015, frame_area * 0.30, 42.0)

    # Keep top 8 candidates by heuristic score to avoid clutter
    candidates.sort(key=lambda c: c["heuristic_score"], reverse=True)
    candidates = candidates[:8]

    classification = classify_cv_features(metrics, candidates)

    return {
        "original_rgb": bgr_to_rgb(resized),
        "processed_rgb": bgr_to_rgb(maps["processed_bgr"]),
        "annotated_rgb": bgr_to_rgb(annotated),
        "metrics": metrics,
        "candidates": candidates,
        **classification,
    }


def analyze_video_frames(video_path: str, sample_every_n: int = 15, max_frames: int = 8) -> List[Dict[str, Any]]:
    """Sample frames from an MP4 video and run OpenCV road analysis on each."""
    cap = cv2.VideoCapture(video_path)
    results: List[Dict[str, Any]] = []
    frame_idx = 0
    try:
        while cap.isOpened() and len(results) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % sample_every_n == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                res = analyze_road_image(pil_img)
                res["frame_index"] = frame_idx
                results.append(res)
            frame_idx += 1
    finally:
        cap.release()
    return results
