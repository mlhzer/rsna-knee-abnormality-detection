"""Unit tests for warm-start helpers. No images or competition data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from rsna_knee.jpeg_utils import choose_series, macro_auc, sample_paths
from rsna_knee.warmstart_plan import PLAN, main


def test_macro_auc_ignores_constant_columns():
    y_true = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 0.0]])
    y_prob = np.array([[0.1, 0.1], [0.2, 0.9], [0.3, 0.8], [0.15, 0.2]])
    score = macro_auc(y_true, y_prob)
    assert np.isfinite(score)
    assert 0.0 <= score <= 1.0


def test_macro_auc_soft_labels_binarize():
    y_true = np.array([[0.1], [0.9], [0.2], [0.8]])
    y_prob = np.array([[0.05], [0.95], [0.1], [0.85]])
    assert macro_auc(y_true, y_prob) == 1.0


def test_choose_series_prefers_fluid_sagittal():
    df = pd.DataFrame(
        {
            "SeriesInstanceUID": ["S_AX", "S_SAG", "S_FS"],
            "Anatomical_Plane": ["Axial", "Sagittal", "Sagittal"],
            "Fluid_Sensitive": [0, 0, 1],
        }
    )
    assert choose_series(df) == ["S_FS"]


def test_sample_paths_linspace(tmp_path: Path):
    files = [tmp_path / f"slice_{i:02d}.jpg" for i in range(10)]
    for f in files:
        f.write_bytes(b"x")
    picked = sample_paths(files, 4)
    assert len(picked) == 4
    assert picked[0] == files[0]
    assert picked[-1] == files[-1]


def test_warmstart_plan_is_json_serializable(capsys):
    assert "goal" in PLAN
    main()
    out = capsys.readouterr().out
    parsed = json.loads(out)
    assert parsed["model"]["task"]
