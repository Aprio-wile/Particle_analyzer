from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.config import PipelineConfig
from src.metrics import summarize_psd
from src.psd_plots import build_psd_figures
from src.segment_watershed import segment_with_watershed
from src.segment_yolo import load_yolo_model, segment_with_yolo

PROJECT_ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Particle Size Analyzer", layout="wide")
st.title("Real-Time CV Object & Particle Size Analyzer")
st.caption("Pixel-based segmentation metrics (no micron calibration set).")


@st.cache_resource
def get_model(resolved_weights: str):
    return load_yolo_model(Path(resolved_weights))


def resolve_weights_path(user_path: str) -> Path:
    p = Path(user_path.strip() or "weights/best.pt")
    if p.is_absolute():
        return p
    # Check relative to app.py first, then current working directory
    candidate = PROJECT_ROOT / p
    return candidate if candidate.exists() else Path.cwd() / p


def draw_contour_ids_and_boxes(
    overlay_bgr: np.ndarray,
    df: pd.DataFrame,
    show_ids: bool = True,
    show_boxes: bool = True,
) -> np.ndarray:
    annotated = overlay_bgr.copy()
    if df.empty:
        return annotated

    for x, row in df.iterrows():
        pid = f"C-{int(x):03d}"
        cx = int(round(float(row.get("cx", 0.0))))
        cy = int(round(float(row.get("cy", 0.0))))
        w_px = float(row.get("bbox_w_px", 0.0))
        h_px = float(row.get("bbox_h_px", 0.0))
        diam = float(row.get("eq_diam_px", 0.0))

        if show_boxes and w_px > 0 and h_px > 0:
            x1 = int(round(cx - w_px / 2.0))
            y1 = int(round(cy - h_px / 2.0))
            x2 = int(round(cx + w_px / 2.0))
            y2 = int(round(cy + h_px / 2.0))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 200, 0), 1)

        if show_ids:
            label = f"{pid} "
            tx = max(4, cx - 18)
            ty = max(14, cy - 8)
            cv2.putText(
                annotated,
                label,
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.3,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                label,
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.3,
                (255, 0, 255),
                1,
                cv2.LINE_AA,
            )
    return annotated


def ensure_contour_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    if "contour_id" not in out.columns:
        out.insert(1, "contour_id", out["id"].apply(lambda x: f"C-{int(x):03d}"))
    if "area_px" in out.columns and "eq_diam_px" not in out.columns:
        out["eq_diam_px"] = np.sqrt(4.0 * out["area_px"] / np.pi).round(2)
    out = out.drop(columns = ['id'])
    return out


with st.sidebar:
    mode = st.radio("Segmentation Backend", ["YOLOv8-seg (best.pt)", "OpenCV Watershed"])
    weights_input = st.text_input("Weights Path", value="weights/best.pt")
    conf = st.slider("YOLO Confidence", 0.05, 0.90, 0.25, 0.05)
    min_area = st.number_input("Min Area (px)", min_value=0, max_value=5000, value=20, step=5)
    gray_thresh = st.slider("Watershed Gray Threshold", 50, 254, 240, 1)
    show_ids = st.checkbox("Show Contour ID & Diameter Labels", value=True)
    show_boxes = st.checkbox("Show Bounding Boxes", value=False)
    auto_fallback = st.checkbox("Fallback to Watershed if YOLO returns 0", value=True)
    if st.button("Clear Model Cache"):
        st.cache_resource.clear()
        st.rerun()

cfg = PipelineConfig(
    weights_path=resolve_weights_path(weights_input),
    conf_threshold=conf,
    min_area_px=int(min_area),
    watershed_gray_thresh=int(gray_thresh),
)

uploaded = st.file_uploader(
    "Upload microscope or particle image",
    type=["png", "jpg", "jpeg", "tif", "tiff"],
)

if uploaded is not None:
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if image_bgr is None:
        st.error("Could not decode the uploaded image.")
        st.stop()

    if mode.startswith("YOLOv8"):
        try:
            model = get_model(str(cfg.weights_path))
            overlay_bgr, df = segment_with_yolo(image_bgr, model, cfg)
            used_backend = f"YOLOv8-seg ({cfg.weights_path.name})"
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

    df = ensure_contour_columns(df)
    annotated_bgr = draw_contour_ids_and_boxes(
        overlay_bgr,
        df,
        show_ids=show_ids,
        show_boxes=show_boxes,
    )

    stats = summarize_psd(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Count", stats["count"])
    c2.metric("D10 (px)", stats["d10_px"])
    c3.metric("D50 (px)", stats["d50_px"])
    c4.metric("D90 (px)", stats["d90_px"])

    col_orig, col_seg = st.columns(2)
    col_orig.image(
        cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB),
        caption="Original",
        use_container_width=True,
    )
    col_seg.image(
        cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB),
        caption=f"Segmented ({used_backend})",
        use_container_width=True,
    )

    hist_fig, cdf_fig = build_psd_figures(df)
    p1, p2 = st.columns(2)
    p1.plotly_chart(hist_fig, use_container_width=True)
    p2.plotly_chart(cdf_fig, use_container_width=True)

    st.subheader("Per-Particle / Contour Table (px)")
    st.dataframe(df, use_container_width=True)

    st.download_button(
        label="Download CSV (px)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="particle_sizes_px.csv",
        mime="text/csv",
    )