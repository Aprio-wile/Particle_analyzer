from __future__ import annotations

import numpy as np
import pandas as pd


def compute_particle_table(
    masks_binary: list[np.ndarray],
    boxes_xyxy: list[tuple[float, float, float, float]] | None = None,
    confidences: list[float] | None = None,
    min_area_px: int = 20,
) -> pd.DataFrame:
    """Compute pixel-based area, equivalent diameter, and aspect ratio per mask."""
    rows: list[dict] = []

    for idx, mask in enumerate(masks_binary):
        mask_bool = mask.astype(bool)
        area_px = int(mask_bool.sum())
        if area_px < min_area_px:
            continue

        ys, xs = np.where(mask_bool)
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())

        if boxes_xyxy is not None and idx < len(boxes_xyxy):
            bx1, by1, bx2, by2 = boxes_xyxy[idx]
            w_px = max(float(bx2 - bx1), 1.0)
            h_px = max(float(by2 - by1), 1.0)
        else:
            w_px = float(x2 - x1 + 1)
            h_px = float(max(y2 - y1 + 1, 1))

        eq_diam_px = float(np.sqrt(4.0 * area_px / np.pi))
        aspect_ratio = float(w_px / h_px)

        row = {
            "id": len(rows),
            "area_px": area_px,
            "eq_diam_px": round(eq_diam_px, 2),
            "bbox_w_px": round(w_px, 1),
            "bbox_h_px": round(h_px, 1),
            "aspect_ratio": round(aspect_ratio, 2),
            "cx": round(float(xs.mean()), 1),
            "cy": round(float(ys.mean()), 1),
        }
        if confidences is not None and idx < len(confidences):
            row["conf"] = round(float(confidences[idx]), 3)

        rows.append(row)

    return pd.DataFrame(rows)


def summarize_psd(df: pd.DataFrame) -> dict[str, float]:
    """Return count and D10/D50/D90 percentiles in pixels."""
    if df.empty or "eq_diam_px" not in df.columns:
        return {"count": 0, "mean_px": 0.0, "d10_px": 0.0, "d50_px": 0.0, "d90_px": 0.0}

    vals = df["eq_diam_px"].to_numpy(dtype=float)
    d10, d50, d90 = np.percentile(vals, [10, 50, 90])
    return {
        "count": int(len(vals)),
        "mean_px": round(float(vals.mean()), 2),
        "d10_px": round(float(d10), 2),
        "d50_px": round(float(d50), 2),
        "d90_px": round(float(d90), 2),
    }