from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PipelineConfig:
    weights_path: Path = Path("weights/best.pt")
    imgsz: int = 640
    conf_threshold: float = 0.05
    max_det: int = 1500
    min_area_px: int = 15
    watershed_gray_thresh: int = 240
    watershed_peak_ratio: float = 0.5