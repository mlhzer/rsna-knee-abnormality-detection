"""Fuse public LLM report-label tables; hard-override with gold rows.

This module is original competition tooling. It expects paths you provide.
It does not ship competition CSVs, study identifiers, or fused label tables.

Typical inputs (not included in this repository):
  - train.csv from the RSNA competition (for gold-labelled rows only)
  - three public LLM soft-label CSVs with StudyInstanceUID + 12 finding columns

Outputs (written only where you point --out-dir):
  - fused_soft_labels.csv
  - fusion_report.json  (aggregate metrics; no absolute machine paths)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import LABELS, UID


def macro_auc(y_true: pd.DataFrame, y_score: pd.DataFrame) -> dict:
    out: dict = {}
    scores: list[float] = []
    for c in LABELS:
        yt = y_true[c].astype(float).values
        ys = y_score[c].astype(float).values
        if len(np.unique(yt)) < 2:
            out[c] = None
            continue
        a = float(roc_auc_score(yt, ys))
        out[c] = a
        scores.append(a)
    out["macro"] = float(np.mean(scores)) if scores else None
    return out


def load_source(path: Path, cols: list[str] | None = None) -> pd.DataFrame:
    df = pd.read_csv(path)
    use = cols or ([UID] + LABELS)
    missing = [c for c in use if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} missing cols: {missing}")
    out = df[use].copy()
    out[UID] = out[UID].astype(str)
    for c in LABELS:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out.drop_duplicates(UID, keep="last")


def fuse_sources(
    train: pd.DataFrame,
    sources: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, dict]:
    """Reliability-weighted soft average with gold hard-override."""
    train = train.copy()
    train[UID] = train[UID].astype(str)
    gold_mask = train[LABELS].notna().all(axis=1)
    gold = train.loc[gold_mask, [UID] + LABELS].copy()
    for c in LABELS:
        gold[c] = gold[c].astype(float)

    quality = {}
    for name, df in sources.items():
        m = gold.merge(df, on=UID, suffixes=("_g", "_p"))
        y_true = m[[f"{c}_g" for c in LABELS]].copy()
        y_true.columns = LABELS
        y_pred = m[[f"{c}_p" for c in LABELS]].copy()
        y_pred.columns = LABELS
        quality[name] = macro_auc(y_true, y_pred)

    all_uids = sorted(set().union(*[set(df[UID]) for df in sources.values()]))
    fused = pd.DataFrame({UID: all_uids})
    weights = {k: max(quality[k]["macro"] or 0.5, 1e-3) for k in sources}

    for c in LABELS:
        num = np.zeros(len(fused), dtype=np.float64)
        den = np.zeros(len(fused), dtype=np.float64)
        for name, df in sources.items():
            s = fused[[UID]].merge(df[[UID, c]], on=UID, how="left")[c].to_numpy(dtype=np.float64)
            w = weights[name]
            ok = np.isfinite(s)
            num[ok] += w * s[ok]
            den[ok] += w
        fused[c] = np.where(den > 0, num / den, 0.5)

    stds = []
    for c in LABELS:
        mats = []
        for df in sources.values():
            mats.append(
                fused[[UID]].merge(df[[UID, c]], on=UID, how="left")[c].to_numpy(dtype=np.float64)
            )
        stack = np.vstack(mats)
        stds.append(np.nanstd(stack, axis=0))
    fused["label_disagreement"] = np.nanmean(np.vstack(stds), axis=0)

    # Evaluate the weighted soft labels before the hard override. Computing
    # this after the override would score copied gold labels against themselves
    # and produce a tautological (usually perfect) in-sample AUC.
    gold_fused = gold.merge(fused, on=UID, suffixes=("_g", "_f"))
    y_true = gold_fused[[f"{c}_g" for c in LABELS]].copy()
    y_true.columns = LABELS
    y_pred = gold_fused[[f"{c}_f" for c in LABELS]].copy()
    y_pred.columns = LABELS
    fused_q = macro_auc(y_true, y_pred)

    fused = fused.set_index(UID)
    gold_i = gold.set_index(UID)
    for uid in gold_i.index:
        if uid in fused.index:
            fused.loc[uid, LABELS] = gold_i.loc[uid, LABELS].astype(float).values
            fused.loc[uid, "label_disagreement"] = 0.0
    fused = fused.reset_index()
    fused["is_gold"] = fused[UID].isin(set(gold[UID])).astype(int)

    report = {
        "n_studies": int(len(fused)),
        "n_gold": int(len(gold)),
        "source_weights": weights,
        "source_quality_vs_gold": quality,
        "fused_quality_vs_gold": fused_q,
        "fused_quality_stage": "pre_gold_override_in_sample",
        "output": "fused_soft_labels.csv",
        "notes": [
            "Soft labels = reliability-weighted mean of the provided LLM sources",
            "Gold rows hard-override fused values",
            "fused_quality_vs_gold is measured before override on the same gold rows used for source calibration; it is in-sample, not independent validation",
            "Not a guarantee of leaderboard lift; intended for warm-start fine-tune only",
        ],
    }
    return fused, report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-csv", type=Path, required=True, help="Competition train.csv (local path)")
    p.add_argument(
        "--source",
        action="append",
        nargs=2,
        metavar=("NAME", "CSV"),
        required=True,
        help="Named soft-label CSV; repeat for each source",
    )
    p.add_argument("--out-dir", type=Path, required=True, help="Directory for fused CSV + report JSON")
    args = p.parse_args(argv)

    train = pd.read_csv(args.train_csv)
    sources = {name: load_source(Path(path)) for name, path in args.source}
    fused, report = fuse_sources(train, sources)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / "fused_soft_labels.csv"
    out_json = args.out_dir / "fusion_report.json"
    fused.to_csv(out_csv, index=False)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"gold studies: {report['n_gold']}")
    for name, q in report["source_quality_vs_gold"].items():
        macro = q.get("macro")
        print(f"{name}: macro AUC vs gold = {macro}")
    print(f"PRE-OVERRIDE IN-SAMPLE FUSED AUC: {report['fused_quality_vs_gold'].get('macro')}")
    print(f"wrote {out_csv.name}")
    print(f"wrote {out_json.name}")


if __name__ == "__main__":
    main()
