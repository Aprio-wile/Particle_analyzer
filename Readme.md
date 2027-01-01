# Particle Size Analyzer

A Streamlit web application for real-time computer vision object/particle segmentation and pixel-based particle size distribution (PSD) analysis. It supports **YOLOv8 instance segmentation** and an **OpenCV Watershed** backend with automatic fallback.

> **Note:** All measurements are reported in **pixels (`px`)**. No micron/physical-scale calibration is currently configured.

---

## Features

- **Dual Segmentation Backends**
  - **YOLOv8-seg** (Ultralytics) using custom weights (`weights/best.pt` by default) with `retina_masks=True`.
  - **OpenCV Watershed** using inverse binary thresholding, morphological opening, connected-component filtering, and L2 distance transform markers.
- **Automatic Fallback:** Automatically switches to OpenCV Watershed if the YOLO weights file is missing or returns zero detections (configurable in the sidebar).
- **Interactive Annotations:** Toggle contour ID labels (`C-000`, `C-001`, ...) and bounding boxes on the segmented overlay.
- **PSD Summary & Visualizations:**
  - KPI metrics: total **Count**, **D10**, **D50**, and **D90** equivalent diameters (px).
  - Side-by-side comparison of the original and segmented images.
  - Interactive **Plotly** histogram (`nbinsx=20`) and cumulative PSD (%) curve.
- **Tabular Inspection & Export:** View per-particle measurements and download results as `particle_sizes_px.csv`.

---

## Project Structure

```text
particle_analyzer/
├── app.py                     # Streamlit web application entry point
├── src/
│   ├── __init__.py
│   ├── config.py              # PipelineConfig dataclass defaults
│   ├── segment_yolo.py        # YOLOv8-seg model loader and inference
│   ├── segment_watershed.py   # OpenCV Watershed segmentation pipeline
│   ├── metrics.py             # Particle table and PSD percentile calculations
│   └── psd_plots.py           # Plotly histogram and cumulative PSD builders
├── weights/
│   └── best.pt                # Trained YOLOv8-seg weights
├── pyproject.toml             # Project metadata and dependencies
├── uv.lock                    # uv lockfile
├── requirements.txt           # Pip dependency list
├── main.py                    # Default template entry script
└── test.py                    # OpenCV installation check script
```

---

## Requirements

- **Python** `>=3.14` (as specified in `pyproject.toml`)
- Core packages:
  - `streamlit>=1.38.0`
  - `ultralytics>=8.3.0`
  - `opencv-python>=5.1.0.95`
  - `numpy>=1.26.0`
  - `pandas>=2.2.0`
  - `plotly>=5.22.0`
  - `pillow>=10.0.0`

---

## Installation

### Option 1: Using `uv` (recommended)

```bash
uv sync
```

### Option 2: Using `pip`

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install opencv-python
```

*(Note: `opencv-python` is listed in `pyproject.toml` but omitted from `requirements.txt`, so install it explicitly if using `pip`.)*

---

## Usage

Start the Streamlit app from the repository root:

```bash
streamlit run app.py
```

Or with `uv`:

```bash
uv run streamlit run app.py
```

Then:
1. Open the local URL printed by Streamlit in your browser.
2. Upload an image (`.png`, `.jpg`, `.jpeg`, `.tif`, or `.tiff`).
3. Adjust segmentation settings from the sidebar.
4. Inspect the annotated segmentation, PSD charts, and particle table, or click **Download CSV (px)** to export the results.

---

## Sidebar Controls

| Control | Default | Description |
| --- | --- | --- |
| **Segmentation Backend** | `YOLOv8-seg (best.pt)` | Choose between YOLOv8-seg and OpenCV Watershed. |
| **Weights Path** | `weights/best.pt` | Path to YOLO `.pt` weights (relative to the project root or cwd, or absolute). |
| **YOLO Confidence** | `0.25` | Minimum detection confidence threshold (`0.05`–`0.90`). |
| **Min Area (px)** | `20` | Minimum mask area in pixels to retain a particle (`0`–`5000`). |
| **Watershed Gray Threshold** | `240` | Inverse grayscale threshold for Watershed foreground extraction (`50`–`254`). |
| **Show Contour ID & Diameter Labels** | Enabled | Draw contour ID labels (`C-000`, ...) on the overlay. |
| **Show Bounding Boxes** | Disabled | Draw axis-aligned bounding boxes on the overlay. |
| **Fallback to Watershed if YOLO returns 0** | Enabled | Run Watershed automatically when YOLO produces no detections. |
| **Clear Model Cache** | — | Clears Streamlit's cached YOLO model and reruns the app. |

---

## Configuration Defaults (`src/config.py`)

Additional pipeline defaults are defined in `PipelineConfig`:

| Field | Default | Notes |
| --- | --- | --- |
| `weights_path` | `Path("weights/best.pt")` | Default YOLO weights path |
| `imgsz` | `640` | YOLO inference image size |
| `conf_threshold` | `0.05` | Overridden by the Streamlit slider (defaults to `0.25` in the UI) |
| `max_det` | `1500` | Maximum YOLO detections per image |
| `min_area_px` | `15` | Overridden by the Streamlit input (defaults to `20` in the UI) |
| `watershed_gray_thresh` | `240` | Overridden by the Streamlit slider |
| `watershed_peak_ratio` | `0.5` | Fraction of max distance transform used for `sure_fg` markers |

---

## Output Metrics & CSV Schema

Each row in the exported `particle_sizes_px.csv` represents one segmented particle/contour:

| Column | Description |
| --- | --- |
| `contour_id` | Formatted particle identifier (e.g., `C-000`) |
| `area_px` | Mask area in pixels |
| `eq_diam_px` | Equivalent circular diameter: $\sqrt{4 \cdot \text{area\_px} / \pi}$ |
| `bbox_w_px` | Bounding box width (px) |
| `bbox_h_px` | Bounding box height (px) |
| `aspect_ratio` | `bbox_w_px / bbox_h_px` |
| `cx`, `cy` | Mask centroid coordinates (px) |
| `conf` | Detection confidence (included for YOLOv8-seg only) |

Summary statistics computed by `summarize_psd()` include `count`, `mean_px`, `d10_px`, `d50_px`, and `d90_px` (the UI displays `Count`, `D10`, `D50`, and `D90`).

---

## Troubleshooting

- **Weights not found:** Ensure `weights/best.pt` exists or update **Weights Path** in the sidebar. If missing, the app warns and falls back to OpenCV Watershed.
- **No particles detected (Watershed):** Lower or raise **Watershed Gray Threshold** depending on image brightness/contrast, and check **Min Area (px)**. Components spanning `>95%` of both image width and height are automatically ignored as background borders.
- **Verify OpenCV install:** Run `python test.py` to print the installed `cv2` version and location..py  # Classical distance-transform + watershed baseline
│   └── segment_yolo.py       # Fine-tuned YOLO instance segmentation inference
└── best.pt                   # Initial model weights (see commit history)


## Streamlit App
- **Live Demo:** [Open Streamlit App](https://particleanalyzer.streamlit.app)
