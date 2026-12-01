"""OpenCV image preprocessing utilities for SafeRoute AI."""
from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np
from PIL import Image


def pil_to_bgr(image: Image.Image) -> np.ndarray:
    """Convert a PIL Image to an OpenCV BGR numpy array."""
    rgb = image.convert("RGB")
    arr = np.array(rgb)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def bgr_to_rgb(bgr: np.ndarray) -> np.ndarray:
    """Convert OpenCV BGR array to RGB for Streamlit display."""
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def preprocess_road_image(
    bgr: np.ndarray, target_width: int = 640
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, float]]:
    """Resize, normalize contrast, and extract edge/grayscale representations."""
    h, w = bgr.shape[:2]
    if w > target_width:
        scale = target_width / float(w)
        resized = cv2.resize(bgr, (target_width, int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        resized = bgr.copy()

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced_gray = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced_gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    # Image quality metrics
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    saturation_mean = float(np.mean(hsv[:, :, 1]))

    # Processed visualization: 3-channel CLAHE + edge overlay
    processed_bgr = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2BGR)
    processed_bgr[edges > 0] = (0, 220, 180)

    maps = {
        "resized": resized,
        "gray": gray,
        "enhanced_gray": enhanced_gray,
        "blurred": blurred,
        "edges": edges,
        "hsv": hsv,
        "processed_bgr": processed_bgr,
    }
    metrics = {
        "width": float(resized.shape[1]),
        "height": float(resized.shape[0]),
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "sharpness": round(laplacian_var, 2),
        "saturation": round(saturation_mean, 2),
    }
    return resized, maps, metrics
