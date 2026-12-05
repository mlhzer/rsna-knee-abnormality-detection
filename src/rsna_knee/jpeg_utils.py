"""Pure helpers shared by the JPEG warm-start trainer (no torch import)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def macro_auc(y_true: np.ndarray, y_prob: np.ndarray, soft_threshold: float = 0.5) -> float:
    """Macro ROC-AUC. Soft targets are binarized at soft_threshold for the metric only."""
    scores = []
    yt_all = np.asarray(y_true, dtype=np.float64)
    yp_all = np.asarray(y_prob, dtype=np.float64)
    for i in range(yt_all.shape[1]):
        yt = yt_all[:, i]
        if np.any((yt > 0.0) & (yt < 1.0)):
            yt_bin = (yt >= soft_threshold).astype(np.int32)
        else:
            yt_bin = yt.astype(np.int32)
        if len(np.unique(yt_bin)) < 2:
            continue
        scores.append(roc_auc_score(yt_bin, yp_all[:, i]))
    return float(np.mean(scores)) if scores else float("nan")


def choose_series(series_df: pd.DataFrame) -> list[str]:
    """Prefer fluid-sensitive sagittal, then any sagittal, then first available."""
    df = series_df.copy()
    if "Fluid_Sensitive" in df.columns:
        hit = df[(df.get("Anatomical_Plane") == "Sagittal") & (df["Fluid_Sensitive"] == 1)]
        if len(hit):
            return hit["SeriesInstanceUID"].astype(str).tolist()[:2]
    if "Anatomical_Plane" in df.columns:
        hit = df[df["Anatomical_Plane"] == "Sagittal"]
        if len(hit):
            return hit["SeriesInstanceUID"].astype(str).tolist()[:2]
    return df["SeriesInstanceUID"].astype(str).tolist()[:2]


def list_jpegs(series_dir: Path) -> list[Path]:
    return sorted(series_dir.glob("*.jpeg")) + sorted(series_dir.glob("*.jpg"))


def sample_paths(files: list[Path], k: int) -> list[Path]:
    if not files:
        return []
    if len(files) <= k:
        out = files[:]
        while len(out) < k:
            out.append(files[-1])
        return out
    idx = np.linspace(0, len(files) - 1, k).round().astype(int)
    return [files[i] for i in idx]
