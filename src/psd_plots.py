from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go


def build_psd_figures(df: pd.DataFrame) -> tuple[go.Figure, go.Figure]:
    hist_fig = go.Figure()
    cdf_fig = go.Figure()

    if df.empty or "eq_diam_px" not in df.columns:
        hist_fig.update_layout(title="PSD Histogram (No Detections)")
        cdf_fig.update_layout(title="Cumulative PSD (No Detections)")
        return hist_fig, cdf_fig

    vals = np.sort(df["eq_diam_px"].to_numpy(dtype=float))
    cdf = np.arange(1, len(vals) + 1) / len(vals) * 100.0

    hist_fig.add_trace(go.Histogram(x=vals, nbinsx=20, name="Count"))
    hist_fig.update_layout(
        title="Particle Size Distribution (px)",
        xaxis_title="Equivalent Diameter (px)",
        yaxis_title="Count",
    )

    cdf_fig.add_trace(go.Scatter(x=vals, y=cdf, mode="lines+markers", name="CDF %"))
    cdf_fig.update_layout(
        title="Cumulative PSD (%)",
        xaxis_title="Equivalent Diameter (px)",
        yaxis_title="Cumulative %",
    )
    return hist_fig, cdf_fig