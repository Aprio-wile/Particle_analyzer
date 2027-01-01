from __future__ import annotations

import numpy as np
import streamlit as st
import cv2
from src.config import PipelineConfig
from src.metrics import summarize_psd
from src.psd_plots import build_psd_figures
from src.segment_watershed import segment_with_watershed
from src.segment_yolo import load_yolo_model, segment_with_yolo

st.set_page_config(page_title="Particle Size Analyzer", layout="wide")
st.title("Real-Time CV Object & Particle Size Analyzer")
st.caption("Pixel-based segmentation metrics (no micron calibration set).")

@st.cache_resource
def get_model(weights_str: str):
    return load_yolo_model(type(PipelineConfig()).weights_path.__class__(weights_str))


with st.sidebar:
    mode = st.radio("Segmentation Backend", ["YOLOv8-seg (best.pt)", "OpenCV Watershed"])
    conf = st.slider("YOLO Confidence", 0.05, 0.90, 0.25, 0.05)
    min_area = st.number_input("Min Area (px)", min_value=5, max_value=5000, value=20, step=5)
    auto_fallback = st.checkbox("Fallback to Watershed if YOLO returns 0", value=True)

cfg = PipelineConfig(conf_threshold=conf, min_area_px=int(min_area))
uploaded = st.file_uploader("Upload microscope or particle image", type=["png", "jpg", "jpeg", "tif", "tiff"])

if uploaded is not None:
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if mode.startswith("YOLOv8"):
        try:
            model = get_model(str(cfg.weights_path))
            overlay_bgr, df = segment_with_yolo(image_bgr, model, cfg)
            used_backend = "YOLOv8-seg"
            if df.empty and auto_fallback:
                overlay_bgr, df = segment_with_watershed(image_bgr, cfg)
                used_backend = "OpenCV Watershed (fallback)"
        except FileNotFoundError as exc:
            st.warning(f"{exc} — using OpenCV Watershed.")
            overlay_bgr, df = segment_with_watershed(image_bgr, cfg)
            used_backend = "OpenCV Watershed"
    else:
        overlay_bgr, df = segment_with_watershed(image_bgr, cfg)
        used_backend = "OpenCV Watershed"

    stats = summarize_psd(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Count", stats["count"])
    c2.metric("D10 (px)", stats["d10_px"])
    c3.metric("D50 (px)", stats["d50_px"])
    c4.metric("D90 (px)", stats["d90_px"])

    col_orig, col_seg = st.columns(2)
    col_orig.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), caption="Original", use_container_width=True)

    col_seg.image(
        cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2GRAY),
        cv2.addWeighted(orig, 0.55, mask_rgb, 0.45, 0),
        caption=f"Segmented ({used_backend})",
        use_container_width=True,
    )

    hist_fig, cdf_fig = build_psd_figures(df)
    p1, p2 = st.columns(2)
    p1.plotly_chart(hist_fig, use_container_width=True)
    p2.plotly_chart(cdf_fig, use_container_width=True)

    st.dataframe(df, use_container_width=True)
    st.download_button(
        label="Download CSV (px)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="particle_sizes_px.csv",
        mime="text/csv",
    )