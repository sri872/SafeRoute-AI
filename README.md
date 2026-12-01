# SAFEROUTE AI
### Intelligent Road Hazard Detection & Risk-Aware Navigation System

SafeRoute AI is a CPU-compatible, offline-first transportation safety platform built with Python 3.12 and Streamlit. It unifies **six AI technologies**—Computer Vision (CV), Deep Learning (DL), Optical Character Recognition (OCR), Natural Language Processing (NLP), Machine Learning (ML), and Retrieval-Augmented Generation (RAG)—with a shared SQLite database, Folium hazard mapping, and NetworkX risk-aware route planning.

---

## Problem Statement & Objectives
Conventional navigation apps optimize primarily for **shortest distance** or **fastest travel time**, ignoring localized road hazards such as potholes, waterlogging, road damage, debris, and construction obstructions. SafeRoute AI bridges this gap by:
1. Detecting and analyzing road surface hazards from images/videos (OpenCV) and traffic objects (Faster R-CNN).
2. Reading and interpreting road warning signs (EasyOCR).
3. Structuring citizen natural-language hazard reports (NLP + TF-IDF).
4. Predicting road risk levels (Scikit-learn Random Forest vs. deterministic risk scoring).
5. Answering road-safety queries grounded in local documents (TF-IDF RAG).
6. Recommending the **Safest Route** using `ROUTE COST = DISTANCE COST + RISK PENALTY`.

---

## System Architecture

```mermaid
flowchart TD
    UI[Streamlit Multi-Page UI] --> DB[(SQLite Database)]
    UI --> CV[OpenCV Road Scanner]
    UI --> DL[PyTorch Faster R-CNN + Demo CNN]
    UI --> OCR[EasyOCR Sign Reader]
    UI --> NLP[NLP Report Analyzer]
    UI --> ML[Scikit-learn Random Forest]
    UI --> RAG[Local TF-IDF RAG Assistant]
    UI --> MAP[Folium Interactive Hazard Map]
    UI --> ROUTE[NetworkX Safe Route Planner]

    CV --> DB
    OCR --> DB
    ML --> DB
    DB --> MAP
    DB --> ROUTE
    KB[(Local Safety Knowledge Base .txt)] --> RAG
```

---

## Six Integrated AI Technologies

| Technology | Implementation | Honest Scope / Limitation |
|---|---|---|
| **Computer Vision (CV)** | OpenCV CLAHE, Canny edges, contour/texture/color heuristics (`core/cv_engine.py`) | Deterministic heuristic surface analysis; returns `UNCERTAIN` on poor-quality frames |
| **Deep Learning (DL)** | Lazy-loaded `fasterrcnn_mobilenet_v3_large_320_fpn` (COCO, CPU) + `RoadSurfaceDemoCNN` (`core/dl_engine.py`) | Faster R-CNN detects COCO traffic objects, not potholes; Demo CNN is explicitly **untrained** |
| **OCR** | EasyOCR English CPU reader + safety keyword rules (`core/ocr_engine.py`) | Requires EasyOCR model weights; never fabricates text if unavailable |
| **NLP** | Regex tokenization, keyword lexicon, TF-IDF cosine matching, entity & urgency extraction (`core/nlp_engine.py`) | Lightweight rule + TF-IDF hybrid |
| **Machine Learning (ML)** | Scikit-learn `RandomForestClassifier` persisted via `joblib` (`core/ml_engine.py`) | **DEMO MODEL** trained on 600 synthetic demonstration rows |
| **RAG** | Local TF-IDF passage retrieval + grounded summary generator (`core/rag_engine.py`) | **LOCAL RAG** over `.txt` files; no external LLM or paid API |

---

## Installation & Setup

```bash
pip install -r requirements.txt
```

## Running the Application

```bash
streamlit run app.py
```

1. Open the sidebar and click **LOAD DEMO DATA** to populate simulated Phagwara/Jalandhar (Punjab, India) corridor hazards.
2. Explore **Dashboard**, **AI Road Scanner**, **OCR Sign Reader**, **NLP Report Analyzer**, **ML Risk Prediction**, **Safety Assistant (RAG)**, **Interactive Hazard Map**, **Safe Route Planner**, **Hazard Reporting**, and **Analytics & Export**.
3. Click **CLEAR DEMO DATA** at any time to remove simulated records.

## Running Tests

```bash
python3 -m pytest -v
```

---

## Demo & Data Disclaimer
- All preloaded locations, hazard reports, and route segments in the Phagwara/Jalandhar corridor are **simulated demonstration data** and do **not** represent live real-world road conditions.
- No paid APIs or API keys are required.
