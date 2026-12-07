from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib import rcParams

OUT = Path(__file__).resolve().parent
NAVY, TEAL, MUTED = "#253746", "#537F7B", "#607381"
RULE, PALE, GOLD = "#D8E1E7", "#F5F8FA", "#A88C56"

rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "text.color": NAVY,
    "axes.edgecolor": "#CBD5DC",
    "axes.linewidth": 0.8,
    "svg.fonttype": "path",
})

fig = plt.figure(figsize=(16, 10.2), facecolor="white")
fig.text(.055, .955, "Reliability-weighted fusion of report-derived labels",
         fontsize=22, weight="semibold", color=NAVY, ha="left")
fig.text(.055, .922,
         "RSNA Knee Abnormality Detection | Original label-fusion method | 12 target findings",
         fontsize=11.5, color=MUTED, ha="left")
fig.add_artist(plt.Line2D([.055, .945], [.895, .895],
                         transform=fig.transFigure, color=RULE, lw=1.2))

positions = {
    "A": [.055, .515, .425, .34],
    "B": [.52, .515, .425, .34],
    "C": [.055, .14, .425, .34],
    "D": [.52, .14, .425, .34],
}
axes = {}
for key, pos in positions.items():
    ax = fig.add_axes(pos)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 1, 1, facecolor="white",
                           edgecolor=RULE, lw=1.0,
                           transform=ax.transAxes, clip_on=False))
    axes[key] = ax

def heading(ax, letter, title, subtitle):
    ax.add_patch(Rectangle((0, .88), 1, .12, facecolor=PALE,
                           edgecolor="none", transform=ax.transAxes))
    ax.text(.035, .94, letter, ha="left", va="center",
            fontsize=12, weight="bold", color=TEAL, transform=ax.transAxes)
    ax.text(.085, .94, title, ha="left", va="center",
            fontsize=12.2, weight="semibold", color=NAVY, transform=ax.transAxes)
    ax.text(.035, .825, subtitle, ha="left", va="center",
            fontsize=9.4, color=MUTED, transform=ax.transAxes)

# A. Inputs and ID alignment
ax = axes["A"]
heading(ax, "A", "Inputs and ID alignment",
        "Reference labels and model-derived prediction tables")
ax.add_patch(Rectangle((.045, .51), .425, .22, facecolor="#F7F9FA",
                       edgecolor="#BBC9D1", lw=.9, transform=ax.transAxes))
ax.text(.065, .665, "Gold-labelled training subset G", fontsize=10.0,
        weight="semibold", transform=ax.transAxes)
ax.text(.065, .595, "Complete labels for all 12 findings",
        fontsize=9.0, transform=ax.transAxes)
ax.text(.065, .54, "G = rows with no missing target labels",
        fontsize=8.5, color=MUTED, transform=ax.transAxes)

ax.add_patch(Rectangle((.53, .51), .425, .22, facecolor="#F7F9FA",
                       edgecolor="#BBC9D1", lw=.9, transform=ax.transAxes))
ax.text(.55, .665, "Soft-label tables S1 ... Ss", fontsize=10.0,
        weight="semibold", transform=ax.transAxes)
ax.text(.55, .595, "StudyInstanceUID + 12 numeric scores",
        fontsize=8.8, transform=ax.transAxes)
ax.text(.55, .54, "Numeric coercion; last duplicate ID retained",
        fontsize=8.0, color=MUTED, transform=ax.transAxes)
ax.text(.5, .405, "Align tables by StudyInstanceUID", ha="center",
        fontsize=10.0, weight="semibold", color=TEAL, transform=ax.transAxes)
ax.plot([.08, .92], [.365, .365], color=RULE, lw=1, transform=ax.transAxes)
ax.text(.08, .29, "Gold subset G", fontsize=9.5,
        weight="semibold", transform=ax.transAxes)
ax.text(.08, .225, "calibrates each source weight",
        fontsize=8.7, color=MUTED, transform=ax.transAxes)
ax.text(.56, .29, "Source-ID union", fontsize=9.5,
        weight="semibold", transform=ax.transAxes)
ax.text(.56, .225, "defines output rows",
        fontsize=8.7, color=MUTED, transform=ax.transAxes)

# B. Source-level calibration
ax = axes["B"]
heading(ax, "B", "Source reliability calibration",
        "Estimate one scalar weight for each prediction source")
ax.text(.055, .735, "1. Join source s with gold rows by study ID",
        fontsize=9.2, weight="semibold", transform=ax.transAxes)
ax.text(.085, .665, "Evaluate a finding only when both gold classes occur.",
        fontsize=8.5, color=MUTED, transform=ax.transAxes)
ax.add_patch(Rectangle((.07, .565), .86, .075, facecolor=PALE,
                       edgecolor=RULE, lw=.7, transform=ax.transAxes))
ax.text(.095, .602, "AUC_sj = ROC_AUC(y_ij, p_sij)",
        fontsize=9.1, family="DejaVu Sans Mono",
        transform=ax.transAxes, va="center")
ax.plot([.055, .945], [.525, .525], color=RULE, lw=.8, transform=ax.transAxes)
ax.text(.055, .47, "2. Average AUC across valid findings",
        fontsize=9.2, weight="semibold", transform=ax.transAxes)
ax.add_patch(Rectangle((.07, .365), .86, .075, facecolor=PALE,
                       edgecolor=RULE, lw=.7, transform=ax.transAxes))
ax.text(.095, .402, "m_s = mean(AUC_sj for j in valid findings)",
        fontsize=8.6, family="DejaVu Sans Mono",
        transform=ax.transAxes, va="center")
ax.plot([.055, .945], [.325, .325], color=RULE, lw=.8, transform=ax.transAxes)
ax.text(.055, .27, "3. Convert macro-AUC to a source weight",
        fontsize=9.2, weight="semibold", transform=ax.transAxes)
ax.add_patch(Rectangle((.07, .155), .86, .085, facecolor="#F0F4F6",
                       edgecolor="#CBD8DF", lw=.8, transform=ax.transAxes))
ax.text(.095, .198, "w_s = max(m_tilde_s, 0.001)",
        fontsize=9.4, family="DejaVu Sans Mono",
        transform=ax.transAxes, va="center")
ax.text(.085, .105, "m_tilde_s = 0.5 if m_s is missing or zero; otherwise m_s.",
        fontsize=8.2, color=MUTED, transform=ax.transAxes)

# C. Weighted aggregation and disagreement
ax = axes["C"]
heading(ax, "C", "Weighted fusion and disagreement",
        "Computed for each output study i and target finding j")
ax.text(.055, .735, "Finite-source set", fontsize=9.4,
        weight="semibold", transform=ax.transAxes)
ax.text(.085, .675, "F_ij = { s : p_sij is finite }",
        fontsize=9.1, family="DejaVu Sans Mono", transform=ax.transAxes)
ax.text(.055, .585, "Reliability-weighted mean",
        fontsize=9.4, weight="semibold", transform=ax.transAxes)
ax.add_patch(Rectangle((.07, .415), .86, .12, facecolor=PALE,
                       edgecolor=RULE, lw=.7, transform=ax.transAxes))
ax.text(.09, .49, "num = sum(w_s * p_sij) over s in F_ij",
        fontsize=8.3, family="DejaVu Sans Mono", transform=ax.transAxes)
ax.text(.09, .455, "den = sum(w_s) over the same finite-source set",
        fontsize=8.0, family="DejaVu Sans Mono", transform=ax.transAxes)
ax.text(.085, .365, "p_hat_ij = num / den; if den = 0, p_hat_ij = 0.5",
        fontsize=8.0, color=MUTED, family="DejaVu Sans Mono",
        transform=ax.transAxes)
ax.plot([.055, .945], [.315, .315], color=RULE, lw=.8, transform=ax.transAxes)
ax.text(.055, .265, "Inter-source disagreement (before gold override)",
        fontsize=9.3, weight="semibold", transform=ax.transAxes)
ax.add_patch(Rectangle((.07, .135), .86, .085, facecolor=PALE,
                       edgecolor=RULE, lw=.7, transform=ax.transAxes))
ax.text(.09, .177, "D_i = nanmean_j( nanstd_s(p_sij) )",
        fontsize=8.6, family="DejaVu Sans Mono",
        transform=ax.transAxes, va="center")
ax.text(.085, .08, "Population SD across available sources; mean across findings.",
        fontsize=8.1, color=MUTED, transform=ax.transAxes)

# D. Gold-label override and output files
ax = axes["D"]
heading(ax, "D", "Gold override and output artifacts",
        "Use the reference labels only after soft-label fusion")
ax.add_patch(Rectangle((.055, .565), .89, .205, facecolor="#F4F8F6",
                       edgecolor="#BFD1C9", lw=.9, transform=ax.transAxes))
ax.text(.08, .72, "For a study i in G:", fontsize=9.5,
        weight="semibold", color=TEAL, transform=ax.transAxes)
ax.text(.10, .655, "p_final_ij = y_ij;  D_i = 0;  is_gold = 1",
        fontsize=9.0, family="DejaVu Sans Mono", transform=ax.transAxes)
ax.text(.08, .595, "All 12 fused scores are replaced by observed labels.",
        fontsize=8.4, color=MUTED, transform=ax.transAxes)
ax.text(.08, .49, "For a study i not in G:", fontsize=9.4,
        weight="semibold", transform=ax.transAxes)
ax.text(.10, .425, "p_final_ij = p_hat_ij;  D_i unchanged;  is_gold = 0",
        fontsize=8.4, family="DejaVu Sans Mono", transform=ax.transAxes)
ax.plot([.055, .945], [.37, .37], color=RULE, lw=.8, transform=ax.transAxes)
ax.text(.055, .315, "Files written by the CLI", fontsize=9.4,
        weight="semibold", transform=ax.transAxes)
ax.add_patch(Rectangle((.07, .19), .86, .075, facecolor=PALE,
                       edgecolor=RULE, lw=.7, transform=ax.transAxes))
ax.text(.09, .228, "fused_soft_labels.csv", fontsize=9.0,
        family="DejaVu Sans Mono", transform=ax.transAxes, va="center")
ax.add_patch(Rectangle((.07, .09), .86, .075, facecolor=PALE,
                       edgecolor=RULE, lw=.7, transform=ax.transAxes))
ax.text(.09, .128, "fusion_report.json", fontsize=9.0,
        family="DejaVu Sans Mono", transform=ax.transAxes, va="center")

# Connectors occupy only the gutters between panels.
for xy1, xy2 in [((.482, .685), (.512, .685)),
                 ((.732, .505), (.732, .485)),
                 ((.482, .31), (.512, .31))]:
    fig.add_artist(FancyArrowPatch(
        xy1, xy2, transform=fig.transFigure, arrowstyle="-|>",
        mutation_scale=12, lw=1.15, color=TEAL))

fig.text(.497, .704, "ID match", fontsize=7.4, color=MUTED, ha="center")
fig.text(.746, .493, "weights", fontsize=7.4, color=MUTED, ha="left")
fig.text(.497, .325, "scores", fontsize=7.4, color=MUTED, ha="center")

# Evaluation note: this is an in-sample diagnostic, not independent validation.
fig.add_artist(plt.Line2D([.055, .945], [.105, .105],
                         transform=fig.transFigure, color=RULE, lw=1.0))
fig.text(.055, .078, "Evaluation caveat", fontsize=9.0,
         weight="bold", color=GOLD, ha="left")
fig.text(.155, .078,
         "fused_quality_vs_gold is measured before override, but on the same gold subset used to fit source weights.",
         fontsize=8.6, color=NAVY, ha="left")
fig.text(.155, .052,
         "It is an in-sample diagnostic, not independent or held-out validation.",
         fontsize=8.6, color=MUTED, ha="left")
fig.text(.055, .027,
         "Source: src/rsna_knee/fuse_llm_labels.py | No competition records, study identifiers, scans or model weights are included.",
         fontsize=7.6, color=MUTED, ha="left")

fig.savefig(OUT / "label-fusion.png", dpi=300, bbox_inches="tight", pad_inches=0.12, facecolor="white")
fig.savefig(OUT / "label-fusion.svg", bbox_inches="tight", pad_inches=0.12, facecolor="white")
print("Rendered label-fusion PNG and SVG in", OUT)
