"""Synthetic tests for label fusion. No competition study IDs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from rsna_knee import LABELS, UID
from rsna_knee.fuse_llm_labels import fuse_sources, load_source, main, macro_auc


def _synth_ids(n: int) -> list[str]:
    return [f"STUDY_SYNTH_{i:04d}" for i in range(n)]


def _label_frame(uids: list[str], fill: float) -> pd.DataFrame:
    data = {UID: uids}
    for c in LABELS:
        data[c] = [fill] * len(uids)
    return pd.DataFrame(data)


def test_macro_auc_perfect_on_hard_labels():
    uids = _synth_ids(20)
    y_true = _label_frame(uids, 0.0)
    y_true.loc[:9, LABELS] = 1.0
    y_score = y_true.copy()
    out = macro_auc(y_true[LABELS], y_score[LABELS])
    assert out["macro"] == 1.0


def test_fuse_hard_overrides_gold(tmp_path: Path):
    soft_uids = _synth_ids(30)
    gold_uids = soft_uids[:5]

    train = _label_frame(soft_uids, float("nan"))
    for i, uid in enumerate(gold_uids):
        train.loc[train[UID] == uid, LABELS] = 1.0 if i % 2 == 0 else 0.0

    src_a = _label_frame(soft_uids, 0.2)
    src_b = _label_frame(soft_uids, 0.8)
    # Make A match gold better on overlapping rows
    for i, uid in enumerate(gold_uids):
        val = 1.0 if i % 2 == 0 else 0.0
        src_a.loc[src_a[UID] == uid, LABELS] = val
        src_b.loc[src_b[UID] == uid, LABELS] = 1.0 - val

    fused, report = fuse_sources(train, {"src_a": src_a, "src_b": src_b})
    assert report["n_gold"] == 5
    assert report["fused_quality_vs_gold"]["macro"] == 1.0
    assert report["source_weights"]["src_a"] > report["source_weights"]["src_b"]

    gold_rows = fused[fused["is_gold"] == 1]
    assert len(gold_rows) == 5
    assert (gold_rows["label_disagreement"] == 0.0).all()


def test_cli_writes_outputs_without_absolute_paths(tmp_path: Path):
    soft_uids = _synth_ids(12)
    gold_uids = soft_uids[:3]

    train = _label_frame(soft_uids, float("nan"))
    train.loc[train[UID].isin(gold_uids), LABELS] = 1.0
    src_a = _label_frame(soft_uids, 0.9)
    src_b = _label_frame(soft_uids, 0.1)

    train_csv = tmp_path / "train.csv"
    a_csv = tmp_path / "a.csv"
    b_csv = tmp_path / "b.csv"
    out_dir = tmp_path / "out"
    train.to_csv(train_csv, index=False)
    src_a.to_csv(a_csv, index=False)
    src_b.to_csv(b_csv, index=False)

    main(
        [
            "--train-csv",
            str(train_csv),
            "--source",
            "alpha",
            str(a_csv),
            "--source",
            "beta",
            str(b_csv),
            "--out-dir",
            str(out_dir),
        ]
    )

    fused = pd.read_csv(out_dir / "fused_soft_labels.csv")
    report = json.loads((out_dir / "fusion_report.json").read_text(encoding="utf-8"))
    assert len(fused) == 12
    assert report["output"] == "fused_soft_labels.csv"
    assert ":" not in report["output"]
    assert "\\" not in report["output"]
    # reload helper
    loaded = load_source(out_dir / "fused_soft_labels.csv")
    assert list(loaded.columns) == [UID] + LABELS


def test_fused_quality_is_measured_before_gold_override():
    """The report must not score hard-overridden gold labels against themselves."""
    uids = _synth_ids(4)
    train = _label_frame(uids, float("nan"))
    gold_values = [0.0, 0.0, 1.0, 1.0]
    for uid, value in zip(uids, gold_values):
        train.loc[train[UID] == uid, LABELS] = value

    # This source ranks every negative above every positive: AUC = 0.0.
    source = _label_frame(uids, 0.0)
    source_values = [0.9, 0.8, 0.7, 0.1]
    for uid, value in zip(uids, source_values):
        source.loc[source[UID] == uid, LABELS] = value

    fused, report = fuse_sources(train, {"inverted": source})

    assert report["fused_quality_vs_gold"]["macro"] == 0.0
    assert report["fused_quality_stage"] == "pre_gold_override_in_sample"
    assert (fused["is_gold"] == 1).all()
    for column in LABELS:
        assert fused[column].tolist() == gold_values
