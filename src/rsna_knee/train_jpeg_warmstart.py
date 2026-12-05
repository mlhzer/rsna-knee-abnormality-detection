"""Warm-start multi-label trainer for RSNA Knee on public JPEG series.

Original training entrypoint written for offline Kaggle GPU runs.
Competition images, fused labels, and model weights are not included here.

Provide paths explicitly, or rely on standard /kaggle/input mounts when
running inside a competition notebook with internet disabled.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import LABELS, UID
from .jpeg_utils import choose_series, list_jpegs, macro_auc, sample_paths

SEED = 42
N_SLICES = int(os.environ.get("RSNA_N_SLICES", "8"))
IMG = 224
BATCH = int(os.environ.get("RSNA_BATCH", "8"))
EPOCHS = int(os.environ.get("RSNA_WARMSTART_EPOCHS", "1"))
LR = float(os.environ.get("RSNA_WARMSTART_LR", "2e-4"))
NUM_WORKERS = int(os.environ.get("RSNA_NUM_WORKERS", "2"))
VAL_FRAC = 0.10
HOLD_GOLD_OUT = os.environ.get("RSNA_HOLD_GOLD_OUT", "1").strip().lower() not in (
    "0",
    "false",
    "no",
)
EARLY_STOP = int(os.environ.get("RSNA_EARLY_STOP", "4"))
LABEL_SMOOTH = float(os.environ.get("RSNA_LABEL_SMOOTH", "0.02"))
MIXUP = float(os.environ.get("RSNA_MIXUP", "0.0"))
BACKBONE = os.environ.get("RSNA_BACKBONE", "convnext_tiny.fb_in22k")


def set_seed(seed: int = SEED) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_dir(cands: list[str | Path]) -> Path:
    for c in cands:
        p = Path(c)
        if p.is_dir():
            return p
    raise FileNotFoundError([str(c) for c in cands])


def _require_torch():
    try:
        import torch
        import torch.nn as nn
        from PIL import Image
        from torch.utils.data import DataLoader, Dataset
    except ImportError as e:
        raise SystemExit(
            "Training extras missing. Install with: pip install -e \".[train]\""
        ) from e
    return torch, nn, Image, DataLoader, Dataset


def build_dataset_classes():
    torch, nn, Image, DataLoader, Dataset = _require_torch()

    class KneeJpegStudyDataset(Dataset):
        def __init__(
            self,
            studies: list[str],
            labels: pd.DataFrame,
            series_df: pd.DataFrame,
            root: Path,
            train: bool,
        ):
            self.studies = studies
            self.labels = labels.set_index(UID)
            self.series_df = series_df
            self.root = root
            self.train = train
            self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

        def __len__(self) -> int:
            return len(self.studies)

        def _load_rgb_stack(self, study: str):
            sdf = self.series_df[self.series_df[UID].astype(str) == study]
            series_ids = choose_series(sdf)
            paths: list[Path] = []
            for sid in series_ids:
                sdir = self.root / "train_series" / study / sid
                if not sdir.is_dir():
                    sdir = self.root / study / sid
                paths.extend(
                    sample_paths(list_jpegs(sdir), max(1, N_SLICES // max(1, len(series_ids))))
                )
            paths = sample_paths(paths, N_SLICES) if paths else []
            imgs = []
            for p in paths:
                im = Image.open(p).convert("RGB").resize((IMG, IMG))
                arr = np.asarray(im, dtype=np.float32) / 255.0
                if self.train:
                    if random.random() < 0.5:
                        arr = arr[:, ::-1, :].copy()
                    if random.random() < 0.35:
                        factor = 0.85 + 0.3 * random.random()
                        arr = np.clip(arr * factor, 0.0, 1.0)
                imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
            if not imgs:
                x = torch.zeros(N_SLICES, 3, IMG, IMG)
            else:
                while len(imgs) < N_SLICES:
                    imgs.append(imgs[-1].clone())
                x = torch.stack(imgs[:N_SLICES], dim=0)
            x = (x - self.mean) / self.std
            return x

        def __getitem__(self, idx: int):
            study = self.studies[idx]
            x = self._load_rgb_stack(study)
            y = self.labels.loc[study, LABELS].astype(np.float32).values
            y = np.clip(y, 0.0, 1.0)
            if self.train and LABEL_SMOOTH > 0:
                y = y * (1.0 - LABEL_SMOOTH) + 0.5 * LABEL_SMOOTH
            return x, torch.from_numpy(y.astype(np.float32)), study

    class SliceMIL(nn.Module):
        def __init__(self, backbone_name: str | None = None, pretrained: bool = True):
            super().__init__()
            import timm

            name = backbone_name or BACKBONE
            self.backbone = timm.create_model(name, pretrained=pretrained, num_classes=0)
            dim = self.backbone.num_features
            self.attn = nn.Sequential(
                nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1)
            )
            self.head = nn.Linear(dim, len(LABELS))
            self.backbone_name = name

        def forward(self, x):
            b, s, c, h, w = x.shape
            feat = self.backbone(x.reshape(b * s, c, h, w)).reshape(b, s, -1)
            a = torch.softmax(self.attn(feat).squeeze(-1), dim=1)
            pooled = (feat * a.unsqueeze(-1)).sum(dim=1)
            return self.head(pooled)

    return KneeJpegStudyDataset, SliceMIL, DataLoader, torch, nn


def train_one_epoch(model, loader, opt, loss_fn, device, torch):
    model.train()
    total = 0.0
    n = 0
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if MIXUP > 0 and x.size(0) > 1:
            lam = float(np.random.beta(MIXUP, MIXUP))
            idx = torch.randperm(x.size(0), device=device)
            x = lam * x + (1.0 - lam) * x[idx]
            y = lam * y + (1.0 - lam) * y[idx]
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        opt.step()
        total += float(loss.item()) * x.size(0)
        n += x.size(0)
    return total / max(n, 1)


def eval_epoch(model, loader, device, torch):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y, _ in loader:
            x = x.to(device, non_blocking=True)
            logits = model(x)
            prob = torch.sigmoid(logits).cpu().numpy()
            ys.append(y.numpy())
            ps.append(prob)
    y_true = np.concatenate(ys, axis=0)
    y_prob = np.concatenate(ps, axis=0)
    return macro_auc(y_true, y_prob)


def resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    if args.jpeg_root:
        jpeg_root = Path(args.jpeg_root)
    else:
        jpeg_root = find_dir(
            [
                "/kaggle/input/rsna-knee-abnormality-detection-jpeg-224x224",
                "/kaggle/input/datasets/alenic/rsna-knee-abnormality-detection-jpeg-224x224",
            ]
        )

    if args.labels_csv:
        labels_csv = Path(args.labels_csv)
    else:
        label_root = find_dir(
            [
                "/kaggle/input/rsna-knee-fused-soft-labels-v2",
                "/kaggle/input/rsna-knee-fused-soft-labels",
            ]
        )
        labels_csv = label_root / "fused_soft_labels.csv"

    if args.series_csv:
        series_csv = Path(args.series_csv)
    else:
        series_csv = jpeg_root / "train_series.csv"
        if not series_csv.is_file():
            series_csv = Path(
                "/kaggle/input/competitions/rsna-knee-abnormality-detection/train_series.csv"
            )

    work = Path(args.work_dir) if args.work_dir else Path("/kaggle/working")
    return jpeg_root, labels_csv, series_csv, work


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jpeg-root", type=Path, default=None)
    parser.add_argument("--labels-csv", type=Path, default=None)
    parser.add_argument("--series-csv", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args(argv)

    global EPOCHS
    if args.epochs is not None:
        EPOCHS = args.epochs

    KneeJpegStudyDataset, SliceMIL, DataLoader, torch, nn = build_dataset_classes()
    set_seed(SEED)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device)

    jpeg_root, labels_csv, series_csv, work = resolve_paths(args)
    work.mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(labels_csv)
    labels[UID] = labels[UID].astype(str)
    for c in LABELS:
        labels[c] = pd.to_numeric(labels[c], errors="coerce").fillna(0.5).clip(0, 1)

    series_df = pd.read_csv(series_csv)
    series_df[UID] = series_df[UID].astype(str)

    present = []
    train_series_root = jpeg_root / "train_series"
    for uid in labels[UID].tolist():
        if (train_series_root / uid).is_dir() or (jpeg_root / uid).is_dir():
            present.append(uid)
    labels = labels[labels[UID].isin(present)].reset_index(drop=True)
    print("usable studies", len(labels))

    gold = labels[labels.get("is_gold", 0) == 1]
    soft = labels[labels.get("is_gold", 0) != 1]
    soft = soft.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    n_val = max(50, int(len(soft) * VAL_FRAC)) if len(soft) else 0
    val_ids = soft.iloc[:n_val][UID].tolist()
    train_ids = soft.iloc[n_val:][UID].tolist()
    if not HOLD_GOLD_OUT:
        train_ids = train_ids + gold[UID].tolist()
        print("WARNING: gold mixed into train (legacy leak mode)")
    print(
        "train",
        len(train_ids),
        "val_soft",
        len(val_ids),
        "gold_guard",
        len(gold),
        "hold_gold_out",
        HOLD_GOLD_OUT,
    )

    train_ds = KneeJpegStudyDataset(train_ids, labels, series_df, jpeg_root, train=True)
    val_ds = KneeJpegStudyDataset(val_ids, labels, series_df, jpeg_root, train=False)
    train_loader = DataLoader(
        train_ds, batch_size=BATCH, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True
    )

    try:
        model = SliceMIL(pretrained=True).to(device)
    except Exception as e:
        print("pretrained load failed, using random init:", e)
        model = SliceMIL(backbone_name="convnext_tiny", pretrained=False).to(device)

    w = torch.ones(len(LABELS), device=device)
    for name in ["Synovitis", "Fracture", "Contusion", "Lateral OA"]:
        w[LABELS.index(name)] = 1.5
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=w)

    resume = os.environ.get("RSNA_WARMSTART_RESUME", "").strip()
    if resume:
        rp = Path(resume) if resume not in ("auto", "1", "true") else Path("")
        if not rp.is_file():
            cands = (
                sorted(Path("/kaggle/input").rglob("warmstart_best.pt"))
                if Path("/kaggle/input").is_dir()
                else []
            )
            rp = cands[0] if cands else rp
        if rp.is_file():
            ck = torch.load(rp, map_location=device, weights_only=False)
            model.load_state_dict(ck["model"], strict=False)
            print("resumed from", rp.name, "prior_val", ck.get("val_macro_auc"))
        else:
            print("resume requested but warmstart_best.pt not found")

    lr_eff = LR
    if resume:
        lr_eff = float(os.environ.get("RSNA_WARMSTART_LR", str(LR * 0.35)))
    opt = torch.optim.AdamW(model.parameters(), lr=lr_eff, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(EPOCHS, 1), eta_min=lr_eff * 0.05
    )
    print("lr_eff", lr_eff, "epochs", EPOCHS, "early_stop", EARLY_STOP)

    best = -1.0
    bad = 0
    history = []
    for epoch in range(1, EPOCHS + 1):
        tr = train_one_epoch(model, train_loader, opt, loss_fn, device, torch)
        va = eval_epoch(model, val_loader, device, torch)
        sched.step()
        history.append(
            {"epoch": epoch, "train_loss": tr, "val_macro_auc": va, "lr": opt.param_groups[0]["lr"]}
        )
        print(f"epoch {epoch}/{EPOCHS} loss={tr:.4f} val_auc={va:.4f}")
        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "labels": LABELS,
            "config": {
                "n_slices": N_SLICES,
                "img": IMG,
                "backbone": BACKBONE,
                "seed": SEED,
                "hold_gold_out": HOLD_GOLD_OUT,
                "lr_eff": lr_eff,
            },
            "val_macro_auc": va,
        }
        torch.save(ckpt, work / f"warmstart_e{epoch}.pt")
        if va > best + 1e-5:
            best = va
            bad = 0
            torch.save(ckpt, work / "warmstart_best.pt")
            print("saved warmstart_best.pt", best)
        else:
            bad += 1
            if EARLY_STOP > 0 and bad >= EARLY_STOP:
                print(f"early stop at epoch {epoch} (patience {EARLY_STOP}, best={best:.4f})")
                break

    if len(gold):
        gold_ds = KneeJpegStudyDataset(gold[UID].tolist(), labels, series_df, jpeg_root, train=False)
        gold_loader = DataLoader(gold_ds, batch_size=BATCH, shuffle=False, num_workers=NUM_WORKERS)
        best_state = torch.load(work / "warmstart_best.pt", map_location=device, weights_only=False)
        model.load_state_dict(best_state["model"])
        g_auc = eval_epoch(model, gold_loader, device, torch)
        print("gold_guard_macro_auc", g_auc)
        history.append({"gold_guard_macro_auc": g_auc})

    receipt = {
        "best_val_macro_auc": best,
        "seconds": round(time.time() - t0, 1),
        "history": history,
        "hold_gold_out": HOLD_GOLD_OUT,
        "early_stop": EARLY_STOP,
        "lr_eff": lr_eff,
        "n_train": len(train_ids),
        "n_val": len(val_ids),
        "device": str(device),
    }
    (work / "train_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(
        "DONE",
        json.dumps({k: receipt[k] for k in ("best_val_macro_auc", "seconds", "n_train", "n_val")}),
    )


if __name__ == "__main__":
    main()
