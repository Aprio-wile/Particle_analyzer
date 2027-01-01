from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from src.config import PipelineConfig
from src.metrics import compute_particle_table


def segment_with_watershed(
    image_bgr: np.ndarray,
    cfg: PipelineConfig,
) -> tuple[np.ndarray, pd.DataFrame]:
    h_img, w_img = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    _, thresh = cv2.threshold(gray, cfg.watershed_gray_thresh, 255, cv2.THRESH_BINARY_INV)
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)

    num_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(opening)
    fg = np.zeros_like(opening)
    for i in range(1, num_cc):
        _, _, w, h, area = cc_stats[i]
        if area >= cfg.min_area_px and not (w > 0.95 * w_img and h > 0.95 * h_img):
            fg[cc_labels == i] = 255

    sure_bg = cv2.dilate(fg, kernel, iterations=3)
    dist = cv2.distanceTransform(fg, cv2.DIST_L2, 5)

    dist_max = float(dist.max())

    if dist_max <= 0:
        return image_bgr.copy(), pd.DataFrame()

    _, sure_fg = cv2.threshold(dist, cfg.watershed_peak_ratio * dist_max, 255, cv2.THRESH_BINARY)
    sure_fg = sure_fg.astype(np.uint8)
    unknown = cv2.subtract(sure_bg, sure_fg)

    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(image_bgr.copy(), markers)

    overlay = image_bgr.copy()
    rng = np.random.default_rng(42)
    masks_binary: list[np.ndarray] = []

    for lbl in sorted(np.unique(markers)):
        if lbl <= 1:
            continue
        mask = (markers == lbl).astype(np.uint8)
        if int(mask.sum()) < cfg.min_area_px:
            continue
        masks_binary.append(mask)

        color = rng.integers(60, 240, size=3, dtype=np.uint8).astype(np.float32)
        roi = overlay[mask == 1].astype(np.float32)
        overlay[mask == 1] = (0.45 * roi + 0.55 * color).astype(np.uint8)

    overlay[markers == -1] = [0, 0, 255]
    df = compute_particle_table(masks_binary=masks_binary, min_area_px=cfg.min_area_px)
    return overlay, df