"""Render reviewer schematics for GitHub README display.

The annotated label-fusion-full PNG is rasterized from its editable SVG source. Install the
optional figures dependencies with: pip install -e ".[figures]".
The two other diagrams are rendered by Matplotlib.
"""
from __future__ import annotations

from pathlib import Path

import cairosvg
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent


def card(ax, xy, wh, title, lines, fc="#f8fafc", ec="#334155", body_size=8.5):
    x, y = xy
    w, h = wh
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.02",
            linewidth=1.8, edgecolor=ec, facecolor=fc,
        )
    )
    ax.text(x + 0.02, y + h - 0.045, title, fontsize=10.5,
            fontweight="bold", color="#0f172a", va="top")
    for i, line in enumerate(lines):
        ax.text(x + 0.02, y + h - 0.095 - i * 0.042, line,
                fontsize=body_size, color="#475569", va="top")


def save(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path.name}: {path.stat().st_size} bytes")


def render_original_vs_adapted():
    fig, ax = plt.subplots(figsize=(11.5, 4.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.02, 0.95, "What produced the selected scores - and what did not",
            fontsize=13, fontweight="bold", color="#0f172a")
    ax.text(0.02, 0.88, "Abstract contribution map - no medical imagery",
            fontsize=9, color="#64748b")
    card(ax, (0.03, 0.12), (0.44, 0.68), "ADAPTED - SELECTED", [
        "Public Kaggle multi-reader notebooks",
        "Run offline on Kaggle GPU (internet off)",
        "Linked in NOTICE - not copied here",
        "",
        "Public 0.958",
        "Private 0.942 / 0.943",
        "Refs 57394636 / 57313017",
    ], fc="#eff6ff", ec="#1d4ed8")
    card(ax, (0.53, 0.12), (0.44, 0.68), "ORIGINAL - THIS REPO", [
        "Soft-label fusion + gold hard-override",
        "Slice-attention JPEG warm-start MIL",
        "Synthetic tests in src/rsna_knee",
        "",
        "Did not beat 0.958",
        "Engineering + documented negative result",
    ], fc="#f8fafc", ec="#334155")
    ax.text(0.02, 0.04,
            "Do not cite selected leaderboard numbers as proof that warm-start won.",
            fontsize=9, color="#64748b")
    save(fig, "original-vs-adapted.png")


def render_label_fusion():
    source = OUT / "label-fusion-full.svg"
    target = OUT / "label-fusion-full.png"
    if not source.exists():
        raise FileNotFoundError(f"Missing editable SVG source: {source}")
    cairosvg.svg2png(url=str(source), write_to=str(target), output_width=2400)
    print(f"wrote {target.name}: {target.stat().st_size} bytes")


def render_warmstart_mil():
    fig, ax = plt.subplots(figsize=(11.5, 3.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.02, 0.92, "Original tooling - warm-start MIL (schematic)",
            fontsize=13, fontweight="bold", color="#0f172a")
    ax.text(0.02, 0.84,
            "Abstract blocks only - competition JPEGs / weights not in this repository",
            fontsize=9, color="#64748b")
    boxes = [
        (0.03, "JPEG slices", "you supply"),
        (0.24, "Backbone", "per-slice feats"),
        (0.45, "Attention pool", "study vector"),
        (0.68, "12-logit head", "multi-label findings"),
    ]
    for x, title, detail in boxes:
        card(ax, (x, 0.42), (0.18, 0.28), title, [detail])
    for i in range(3):
        x0 = boxes[i][0] + 0.18; x1 = boxes[i + 1][0]
        ax.annotate("", xy=(x1, 0.56), xytext=(x0, 0.56),
                    arrowprops=dict(arrowstyle="->", color="#334155", lw=1.5))
    card(ax, (0.24, 0.12), (0.42, 0.20),
         "Gold rows held out of train (default)",
         ["post-hoc gold AUC is a guard, not the train objective"],
         fc="#ecfdf5", ec="#047857")
    ax.text(0.02, 0.03,
            "Scored blends of this reader did not surpass the selected public 0.958 baselines.",
            fontsize=9, color="#64748b")
    save(fig, "warmstart-mil.png")


def main():
    render_original_vs_adapted()
    render_label_fusion()
    render_warmstart_mil()


if __name__ == "__main__":
    main()
