from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from src.config import PipelineConfig
from src.metrics import compute_particle_table


def load_yolo_model(weights_path: Path) -> YOLO:
    if not weights_path.exists():
        raise FileNotFoundError(f"YOLO weights not found at: {weights_path}")
    return YOLO(str(weights_path))


def segment_with_yolo(
    image_bgr: np.ndarray,
    model: YOLO,
    cfg: PipelineConfig,
) -> tuple[np.ndarray, pd.DataFrame]:
    h_img, w_img = image_bgr.shape[:2]
    result = model.predict(
        source=image_bgr,
        conf=cfg.conf_threshold,
        imgsz=cfg.imgsz,
        max_det=cfg.max_det,
        retina_masks=True,
        verbose=False,
    )[0]
    overlay_bgr = result.plot(boxes=True, labels=False, conf=False, masks=True)

    masks_binary: list[np.ndarray] = []
    boxes_xyxy: list[tuple[float, float, float, float]] = []
    confs: list[float] = []


    if result.masks is not None and len(result.masks.data) > 0:
        masks_np = result.masks.data.cpu().numpy()
        boxes_np = result.boxes.xyxy.cpu().numpy()
        confs_np = result.boxes.conf.cpu().numpy()

        for i, m in enumerate(masks_np):
            mask = (m > 0.25).astype(np.uint8)
            if mask.shape != (h_img, w_img):
                mask = cv2.resize(mask, (w_img, h_img), interpolation=cv2.INTER_NEAREST)
            masks_binary.append(mask)
            x1, y1, x2, y2 = boxes_np[i]
            boxes_xyxy.append((float(x1), float(y1), float(x2), float(y2)))
            confs.append(float(confs_np[i]))



    df = compute_particle_table(
        masks_binary=masks_binary,
        boxes_xyxy=boxes_xyxy,
        confidences=confs,
        min_area_px=cfg.min_area_px,

    )
    return overlay_bgr, df