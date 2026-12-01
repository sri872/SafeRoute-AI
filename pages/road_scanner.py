"""Module 2 & 3 — AI Road Scanner (OpenCV Computer Vision + Deep Learning)."""
from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image

from config import DEMO_LOCATIONS
from core.cv_engine import analyze_road_image, analyze_video_frames
from core.dl_engine import run_demo_cnn_architecture, run_faster_rcnn
from database.database import add_hazard_report, add_road_scan
from utils.helpers import render_page_header
from utils.sample_data import ensure_sample_images

render_page_header("AI Road Scanner (OpenCV CV + Deep Learning)")

sample_imgs = ensure_sample_images()
source_mode = st.radio(
    "Select Input Source",
    ["Upload Road Image (JPG/PNG)", "Use Sample Demo Image", "Upload MP4 Video (OpenCV Frame Scan)"],
    horizontal=True,
)

selected_image: Image.Image | None = None
filename = "sample_image.png"

if source_mode == "Upload Road Image (JPG/PNG)":
    uploaded = st.file_uploader("Upload Road Image", type=["jpg", "jpeg", "png"])
    if uploaded:
        selected_image = Image.open(uploaded)
        filename = uploaded.name
elif source_mode == "Use Sample Demo Image":
    choice = st.selectbox("Choose Sample Road Image", [k for k in sample_imgs if "Sign" not in k])
    selected_image = Image.open(sample_imgs[choice])
    filename = sample_imgs[choice].name
else:
    video_file = st.file_uploader("Upload MP4 Road Video", type=["mp4"])
    if video_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(video_file.read())
            tmp_path = tmp.name
        with st.spinner("Sampling video frames with OpenCV..."):
            frame_results = analyze_video_frames(tmp_path, sample_every_n=20, max_frames=5)
        if not frame_results:
            st.error("Could not extract frames from the uploaded MP4 video.")
        else:
            st.success(f"Analyzed {len(frame_results)} sampled frames.")
            for fr in frame_results:
                with st.expander(f"Frame #{fr['frame_index']} — {fr['risk_category']} (Risk {fr['risk_score']}/100)"):
                    c1, c2 = st.columns(2)
                    c1.image(fr["original_rgb"], caption="Original Frame", use_container_width=True)
                    c2.image(fr["annotated_rgb"], caption="OpenCV Annotated Frame", use_container_width=True)
                    st.write(fr["explanation"])

if selected_image is not None:
    st.subheader("1. OpenCV Road Surface Analysis (Heuristic CV)")
    with st.spinner("Running OpenCV preprocessing, edge, contour, texture, and color analysis..."):
        cv_res = analyze_road_image(selected_image)

    i1, i2, i3 = st.columns(3)
    i1.image(cv_res["original_rgb"], caption="Original Image", use_container_width=True)
    i2.image(cv_res["processed_rgb"], caption="Processed (CLAHE + Canny Edges)", use_container_width=True)
    i3.image(cv_res["annotated_rgb"], caption="Annotated Hazard Candidates", use_container_width=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Risk Category", cv_res["risk_category"])
    m2.metric("Severity", cv_res["severity"])
    m3.metric("Analysis Score", f"{cv_res['risk_score']} / 100")
    m4.metric("Heuristic Confidence", f"{cv_res['confidence'] * 100:.0f}%")

    st.info(f"**Analysis Source:** {cv_res['analysis_source']}")
    st.write(f"**Detected Conditions:** {', '.join(cv_res['detected_conditions'])}")
    st.write(f"**Explanation:** {cv_res['explanation']}")
    st.success(f"**Recommended Action:** {cv_res['recommended_action']}")

    with st.expander("Image Quality & Candidate Region Details"):
        st.json({"image_metrics": cv_res["metrics"], "candidates": cv_res["candidates"]})

    st.divider()
    st.subheader("Save Scan Result to Database")
    loc_names = [l["name"] for l in DEMO_LOCATIONS]
    save_loc = st.selectbox("Associate with Location", loc_names)
    if st.button("Save Scan to SQLite Database", type="primary"):
        scan_id = add_road_scan(
            filename=filename,
            risk_category=cv_res["risk_category"],
            severity=cv_res["severity"],
            confidence=cv_res["confidence"],
            analysis_source=cv_res["analysis_source"],
            detected_conditions=cv_res["detected_conditions"],
            explanation=cv_res["explanation"],
            recommended_action=cv_res["recommended_action"],
            risk_score=cv_res["risk_score"],
        )
        loc_obj = next(l for l in DEMO_LOCATIONS if l["name"] == save_loc)
        primary_cond = cv_res["detected_conditions"][0]
        mapped_type = (
            "Pothole" if "Pothole" in primary_cond
            else "Waterlogging" if "Water" in primary_cond
            else "Road Damage" if "Damage" in primary_cond
            else "Other"
        )
        add_hazard_report(
            hazard_type=mapped_type,
            severity=cv_res["severity"],
            description=f"[CV Scan {scan_id}] {cv_res['explanation']}",
            location_name=loc_obj["name"],
            latitude=loc_obj["lat"],
            longitude=loc_obj["lon"],
            risk_score=cv_res["risk_score"],
            source="CV Road Scanner",
            is_demo=False,
        )
        st.success(f"Saved scan `{scan_id}` and logged hazard report for {save_loc}!")

    st.divider()
    st.subheader("2. Deep Learning Module (Faster R-CNN + Untrained CNN Architecture)")
    col_dl1, col_dl2 = st.columns(2)

    with col_dl1:
        st.markdown("#### Pretrained Faster R-CNN (COCO Objects)")
        conf_thresh = st.slider("Detection Confidence Threshold", 0.25, 0.85, 0.45, 0.05)
        if st.button("Run Faster R-CNN (CPU)"):
            with st.spinner("Running Faster R-CNN inference on CPU..."):
                dl_res = run_faster_rcnn(selected_image, confidence_threshold=conf_thresh)
            st.caption(f"Model Status: {dl_res['model_status']}")
            st.warning(dl_res["note"])
            if dl_res["available"]:
                st.image(dl_res["annotated_rgb"], caption=f"Faster R-CNN ({dl_res['inference_time_ms']} ms)", use_container_width=True)
                if dl_res["detections"]:
                    st.dataframe(dl_res["detections"], use_container_width=True)
                else:
                    st.info("No COCO objects detected above threshold.")

    with col_dl2:
        st.markdown("#### Lightweight CNN Architecture Demo")
        if st.button("Inspect Untrained CNN Forward Pass"):
            cnn_res = run_demo_cnn_architecture(selected_image)
            st.warning(f"**{cnn_res['label']}** — {cnn_res['warning']}")
            st.write(f"Parameters: `{cnn_res['param_count']:,}` | Input Tensor: `{cnn_res['input_shape']}` | Inference: `{cnn_res['inference_time_ms']} ms`")
            st.json(cnn_res["raw_output"])
