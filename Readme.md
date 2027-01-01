# Real-Time CV Object & Particle Size Analyzer (Year 2 Engineering Scope)

A calibrated computer vision pipeline for instance segmentation, touching-grain separation, particle metrology, and particle size distribution (PSD) reporting. Built as a 2nd-year engineering upgrade over baseline notebook demos—moving from generic weights and ad-hoc plots to modular `src/` components, synthetic verification, and benchmarked trade-offs.

> **Context:** Aligned with the [Particle Analyzer GitHub Repo](https://github.com/Aprio-wile/https---github.com-Aprio-wile-Particle_analyzer/tree/master) (`src/` layout) and the [Notion Project Brief](https://app.notion.com/p/Real-Time-CV-Object-Particle-Size-Analyzer-42dda98d76cf818d84eaf096213bbe33). A legacy Colab scratchpad (`real time cv object and particle size detectin.ipynb`) is kept separate as archive material and is not part of this pipeline.

---

## Repository Structure

```text
.
├── src/
│   ├── __init__.py
│   ├── config.py             # Calibration, thresholds, border filters & runtime config
│   ├── metrics.py            # Shape descriptors, border exclusion & D10/D50/D90 PSD
│   ├── psd_plots.py          # Number/volume-weighted PSD histograms, CDFs & comparisons
│   ├── segment_watershed.py  # Classical distance-transform + watershed baseline
│   └── segment_yolo.py       # Fine-tuned YOLO instance segmentation inference
└── best.pt                   # Initial model weights (see commit history)
