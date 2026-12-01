"""Module 4 — OCR Road Sign & Warning Reader."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st
from PIL import Image

from core.ocr_engine import run_ocr
from database.database import add_ocr_result, get_ocr_results
from utils.helpers import render_page_header
from utils.sample_data import ensure_sample_images

render_page_header("OCR Road Sign & Warning Reader (EasyOCR)")

sample_imgs = ensure_sample_images()
mode = st.radio("Input Source", ["Upload Road Sign / Text Image", "Use Sample Road Sign"], horizontal=True)

img: Image.Image | None = None
fname = "demo_road_work_sign.png"

if mode == "Upload Road Sign / Text Image":
    up = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])
    if up:
        img = Image.open(up)
        fname = up.name
else:
    img = Image.open(sample_imgs["Demo Road Sign (OCR)"])

if img is not None:
    if st.button("Extract & Interpret Sign Text", type="primary"):
        with st.spinner("Running EasyOCR on CPU..."):
            res = run_ocr(img)

        c1, c2 = st.columns(2)
        c1.image(img, caption="Original Image", use_container_width=True)
        c2.image(res["annotated_rgb"], caption="OCR Detected Regions", use_container_width=True)

        st.caption(f"Engine Status: {res['status']}")
        if not res["available"]:
            st.error(res["interpretation"])
        else:
            st.metric("Mean OCR Confidence", f"{res['mean_confidence'] * 100:.1f}%")
            st.text_area("Extracted Text", value=res["extracted_text"], height=90)

            if res["detected_warnings"]:
                st.warning("**Safety Warnings Detected:** " + " | ".join(res["detected_warnings"]))
            st.info(f"**Safety Interpretation:** {res['interpretation']}")

            if res["regions"]:
                st.dataframe(pd.DataFrame(res["regions"]), use_container_width=True)

            add_ocr_result(
                filename=fname,
                extracted_text=res["extracted_text"],
                mean_confidence=res["mean_confidence"],
                detected_warnings=res["detected_warnings"],
                interpretation=res["interpretation"],
            )

            export_payload = json.dumps(
                {
                    "filename": fname,
                    "extracted_text": res["extracted_text"],
                    "mean_confidence": res["mean_confidence"],
                    "detected_warnings": res["detected_warnings"],
                    "interpretation": res["interpretation"],
                },
                indent=2,
            )
            st.download_button(
                "Export OCR Result (JSON)",
                data=export_payload,
                file_name=f"ocr_{fname}.json",
                mime="application/json",
            )

with st.expander("Recent OCR History (SQLite)"):
    hist = get_ocr_results(limit=15)
    if hist:
        st.dataframe(pd.DataFrame(hist), use_container_width=True)
    else:
        st.info("No OCR scans saved yet.")
