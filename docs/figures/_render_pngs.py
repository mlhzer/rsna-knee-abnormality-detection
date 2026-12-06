"""Render schematic PNGs for GitHub README (no medical imagery)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent


def card(ax, xy, wh, title, lines, fc="#f8fafc", ec="#334155"):
    x, y = xy
    w, h = wh
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.02",
            linewidth=1.8,
            edgecolor=ec,
            facecolor=fc,
        )
    )
    ax.text(x + 0.02, y + h - 0.045, title, fontsize=11, fontweight="bold", color="#0f172a", va="top")
    for i, line in enumerate(lines):
        ax.text(x + 0.02, y + h - 0.095 - i * 0.04, line, fontsize=9, color="#475569", va="top")


def save(fig, name: str) -> None:
    path = OUT / name
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path, path.stat().st_size)


def main() -> None:
    # 1) original vs adapted
    fig, ax = plt.subplots(figsize=(11.5, 4.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(
        0.02,
        0.95,
        "What produced the selected scores - and what did not",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
    )
    ax.text(0.02, 0.88, "Abstract contribution map - no medical imagery", fontsize=9, color="#64748b")
    card(
        ax,
        (0.03, 0.12),
        (0.44, 0.68),
        "ADAPTED - SELECTED",
        [
            "Public Kaggle multi-reader notebooks",
            "Run offline on Kaggle GPU (internet off)",
            "Linked in NOTICE - not copied here",
            "",
            "Public 0.958",
            "Private 0.942 / 0.943",
            "Refs 57394636 / 57313017",
        ],
        fc="#eff6ff",
        ec="#1d4ed8",
    )
    card(
        ax,
        (0.53, 0.12),
        (0.44, 0.68),
        "ORIGINAL - THIS REPO",
        [
            "Soft-label fusion + gold hard-override",
            "Slice-attention JPEG warm-start MIL",
            "Synthetic tests in src/rsna_knee",
            "",
            "Did not beat 0.958",
            "Engineering + documented negative result",
        ],
        fc="#f8fafc",
        ec="#334155",
    )
    ax.text(
        0.02,
        0.04,
        "Do not cite selected LB numbers as proof that warm-start won.",
        fontsize=9,
        color="#64748b",
    )
    save(fig, "original-vs-adapted.png")

    # 2) label fusion
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(
        0.02,
        0.96,
        "Original tooling - soft-label fusion (schematic)",
        fontsize=13,
        fontweight="bold",
    )
    ax.text(
        0.02,
        0.90,
        "No MRI / no study identifiers / no competition CSVs in this figure",
        fontsize=9,
        color="#64748b",
    )
    ys = [0.72, 0.52, 0.32]
    for y, name in zip(ys, ["LLM table A", "LLM table B", "LLM table C"]):
        card(ax, (0.04, y), (0.20, 0.14), name, ["soft labels"])
    card(ax, (0.04, 0.10), (0.20, 0.12), "Gold-labelled rows", [], fc="#ecfdf5", ec="#047857")
    card(
        ax,
        (0.36, 0.40),
        (0.26, 0.28),
        "Reliability weights",
        ["w = max(AUC vs gold, eps)", "per-finding weighted mean"],
        fc="#fff7ed",
        ec="#c2410c",
    )
    card(
        ax,
        (0.70, 0.34),
        (0.26, 0.36),
        "Hard override + outputs",
        [
            "gold replaces fused values",
            "is_gold=1, disagreement=0",
            "fused_soft_labels.csv",
            "fusion_report.json",
        ],
        fc="#eff6ff",
        ec="#1d4ed8",
    )
    for y in ys:
        ax.annotate(
            "",
            xy=(0.36, 0.54),
            xytext=(0.24, y + 0.07),
            arrowprops=dict(arrowstyle="->", color="#334155", lw=1.5),
        )
    ax.annotate(
        "",
        xy=(0.70, 0.52),
        xytext=(0.62, 0.54),
        arrowprops=dict(arrowstyle="->", color="#334155", lw=1.5),
    )
    ax.annotate(
        "",
        xy=(0.70, 0.42),
        xytext=(0.24, 0.16),
        arrowprops=dict(arrowstyle="->", color="#047857", lw=1.5, linestyle="--"),
    )
    ax.text(
        0.02,
        0.03,
        "Supports research training - did not produce the selected 0.958 scores",
        fontsize=9,
        color="#334155",
    )
    save(fig, "label-fusion.png")

    # 3) warmstart mil
    fig, ax = plt.subplots(figsize=(11.5, 3.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(
        0.02,
        0.92,
        "Original tooling - warm-start MIL (schematic)",
        fontsize=13,
        fontweight="bold",
    )
    ax.text(
        0.02,
        0.84,
        "Abstract blocks only - competition JPEGs / weights not in this repository",
        fontsize=9,
        color="#64748b",
    )
    boxes = [
        (0.03, "JPEG slices", "you supply"),
        (0.24, "Backbone", "per-slice feats"),
        (0.45, "Attention pool", "study vector"),
        (0.68, "12-logit head", "multi-label findings"),
    ]
    for x, t, s in boxes:
        card(ax, (x, 0.42), (0.18, 0.28), t, [s])
    for i in range(3):
        x0 = boxes[i][0] + 0.18
        x1 = boxes[i + 1][0]
        ax.annotate(
            "",
            xy=(x1, 0.56),
            xytext=(x0, 0.56),
            arrowprops=dict(arrowstyle="->", color="#334155", lw=1.5),
        )
    card(
        ax,
        (0.24, 0.12),
        (0.42, 0.20),
        "Gold rows held out of train (default)",
        ["post-hoc gold AUC is a guard, not the train objective"],
        fc="#ecfdf5",
        ec="#047857",
    )
    ax.text(
        0.02,
        0.03,
        "Scored blends of this reader did not surpass the selected public 0.958 baselines.",
        fontsize=9,
        color="#64748b",
    )
    save(fig, "warmstart-mil.png")
    print("done")


if __name__ == "__main__":
    main()
