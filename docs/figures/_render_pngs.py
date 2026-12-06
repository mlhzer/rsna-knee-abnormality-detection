"""Render schematic PNGs for GitHub README (no medical imagery)."""
from __future__ import annotations

from pathlib import Path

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
    fig, ax = plt.subplots(figsize=(12.5, 5.3))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.02, 0.96, "Original tooling - soft-label fusion (schematic)",
            fontsize=13, fontweight="bold", color="#0f172a")
    ax.text(0.02, 0.90,
            "No MRI / no study identifiers / no competition CSVs in this figure",
            fontsize=9, color="#64748b")
    for y, name in zip([0.72, 0.52, 0.32], ["LLM table A", "LLM table B", "LLM table C"]):
        card(ax, (0.04, y), (0.20, 0.14), name, ["soft labels"], body_size=8.5)
    card(ax, (0.04, 0.10), (0.20, 0.12), "Gold-labelled rows", [],
         fc="#ecfdf5", ec="#047857")
    card(ax, (0.33, 0.37), (0.37, 0.34), "Source-level reliability weights", [
        "w_s = max(macro_AUC_s or 0.5, 1e-3)",
        "Aggregate macro-AUC vs gold-labelled rows",
        "0.5 fallback when missing or zero; floor 1e-3",
        "Same source weight reused for every finding",
        "Weighted mean over available source values",
    ], fc="#fff7ed", ec="#c2410c", body_size=8.0)
    card(ax, (0.75, 0.34), (0.23, 0.42), "Gold override + outputs", [
        "Gold rows replace fused values",
        "is_gold = 1; disagreement = 0",
        "fused_soft_labels.csv",
        "fusion_report.json",
        "(no absolute paths)",
    ], fc="#eff6ff", ec="#1d4ed8", body_size=8.2)
    for y in [0.79, 0.59, 0.39]:
        ax.annotate("", xy=(0.33, 0.55), xytext=(0.24, y),
                    arrowprops=dict(arrowstyle="->", color="#334155", lw=1.5))
    ax.annotate("", xy=(0.75, 0.55), xytext=(0.70, 0.55),
                arrowprops=dict(arrowstyle="->", color="#334155", lw=1.5))
    # Gold-labelled rows are used to measure source reliability.
    ax.annotate("", xy=(0.31, 0.34), xytext=(0.24, 0.16),
                arrowprops=dict(arrowstyle="->", color="#047857", lw=1.4,
                                linestyle="--"))
    ax.text(0.02, 0.03,
            "Gold rows set source weights and hard-override outputs; this path did not produce 0.958",
            fontsize=9, color="#334155")
    save(fig, "label-fusion.png")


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
