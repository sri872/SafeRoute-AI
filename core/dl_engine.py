"""Deep Learning Engine: Pretrained Faster R-CNN (COCO) + Untrained Demo CNN Architecture."""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

# Standard COCO class names (subset relevant to road scenes + full index mapping)
COCO_INSTANCE_CATEGORY_NAMES = [
    "__background__", "person", "bicycle", "car", "motorcycle", "airplane", "bus",
    "train", "truck", "boat", "traffic light", "fire hydrant", "N/A", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "N/A", "backpack", "umbrella", "N/A",
    "N/A", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "N/A", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "N/A", "dining table", "N/A", "N/A",
    "toilet", "N/A", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "N/A", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

_FASTER_RCNN_MODEL: Optional[torch.nn.Module] = None
_MODEL_STATUS: str = "Not loaded yet (lazy initialization)"


class RoadSurfaceDemoCNN(nn.Module):
    """Lightweight CNN architecture for demonstration purposes only.

    WARNING: This model is UNTRAINED (random weights). It demonstrates CNN
    forward-pass tensor shapes and architecture only; it must NOT be used for
    real road-hazard predictions.
    """

    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def get_faster_rcnn_model() -> Tuple[Optional[torch.nn.Module], str]:
    """Lazily load CPU Faster R-CNN MobileNetV3-Large 320 FPN."""
    global _FASTER_RCNN_MODEL, _MODEL_STATUS
    if _FASTER_RCNN_MODEL is not None:
        return _FASTER_RCNN_MODEL, _MODEL_STATUS

    try:
        from torchvision.models.detection import (
            FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
            fasterrcnn_mobilenet_v3_large_320_fpn,
        )

        weights = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
        model = fasterrcnn_mobilenet_v3_large_320_fpn(weights=weights)
        model.eval()
        model.to("cpu")
        _FASTER_RCNN_MODEL = model
        _MODEL_STATUS = "Loaded: Faster R-CNN MobileNetV3-Large 320 FPN (COCO Pretrained, CPU)"
        return _FASTER_RCNN_MODEL, _MODEL_STATUS
    except Exception as exc:
        _MODEL_STATUS = f"Unavailable (pretrained weights could not be loaded: {exc})"
        return None, _MODEL_STATUS


def run_faster_rcnn(
    image: Image.Image, confidence_threshold: float = 0.45
) -> Dict[str, Any]:
    """Run Faster R-CNN object detection on CPU and annotate detected COCO objects."""
    model, status = get_faster_rcnn_model()
    rgb = np.array(image.convert("RGB"))
    annotated = rgb.copy()

    if model is None:
        return {
            "available": False,
            "model_status": status,
            "detections": [],
            "annotated_rgb": annotated,
            "inference_time_ms": 0.0,
            "note": (
                "Pretrained Faster R-CNN weights are unavailable. "
                "Note: Even when loaded, COCO Faster R-CNN detects traffic objects "
                "(cars, buses, pedestrians, stop signs, traffic lights), NOT potholes or waterlogging."
            ),
        }

    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model([tensor])[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    detections: List[Dict[str, Any]] = []
    boxes = outputs["boxes"].cpu().numpy()
    labels = outputs["labels"].cpu().numpy()
    scores = outputs["scores"].cpu().numpy()

    for box, label_idx, score in zip(boxes, labels, scores):
        if score < confidence_threshold:
            continue
        cls_name = (
            COCO_INSTANCE_CATEGORY_NAMES[int(label_idx)]
            if int(label_idx) < len(COCO_INSTANCE_CATEGORY_NAMES)
            else f"class_{label_idx}"
        )
        x1, y1, x2, y2 = [int(v) for v in box]
        detections.append(
            {
                "class": cls_name,
                "confidence": round(float(score), 3),
                "bbox": [x1, y1, x2, y2],
            }
        )
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (34, 197, 94), 2)
        cv2.putText(
            annotated,
            f"{cls_name} {score:.2f}",
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (34, 197, 94),
            2,
            cv2.LINE_AA,
        )

    return {
        "available": True,
        "model_status": status,
        "detections": detections,
        "annotated_rgb": annotated,
        "inference_time_ms": round(elapsed_ms, 1),
        "note": (
            "COCO Faster R-CNN detects vehicles, pedestrians, and traffic signs. "
            "It does NOT detect potholes, cracks, or waterlogging — use the OpenCV Road Scanner for surface heuristics."
        ),
    }


def run_demo_cnn_architecture(image: Image.Image) -> Dict[str, Any]:
    """Run a forward pass through the UNTRAINED demonstration CNN."""
    demo_model = RoadSurfaceDemoCNN(num_classes=5)
    demo_model.eval()
    resized = image.convert("RGB").resize((128, 128))
    tensor = torch.from_numpy(np.array(resized)).permute(2, 0, 1).unsqueeze(0).float() / 255.0

    t0 = time.perf_counter()
    with torch.no_grad():
        logits = demo_model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).numpy()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    classes = ["Normal", "Pothole", "Waterlogging", "Road Damage", "Debris"]
    param_count = sum(p.numel() for p in demo_model.parameters())
    return {
        "label": "UNTRAINED DEMONSTRATION MODEL (Model Architecture Only)",
        "param_count": param_count,
        "input_shape": list(tensor.shape),
        "inference_time_ms": round(elapsed_ms, 2),
        "raw_output": {c: round(float(p), 4) for c, p in zip(classes, probs)},
        "warning": (
            "This CNN has random uninitialized weights and has NOT been trained on any road-hazard dataset. "
            "Output probabilities are shown solely to demonstrate PyTorch tensor flow."
        ),
    }
