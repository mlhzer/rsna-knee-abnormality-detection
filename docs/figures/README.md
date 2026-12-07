# Figures

Reviewer-facing scientific schematics. They contain **no** medical images, study identifiers, competition CSVs, or model weights.

| File | Purpose |
| --- | --- |
| [original-vs-adapted.png](original-vs-adapted.png) | Separates adapted scoring entries from original engineering work |
| [label-fusion.png](label-fusion.png) | Final composition: title and caveat as separate text, with the A–D figure in the centre |
| [label-fusion-panels.png](label-fusion-panels.png) | Panel-only crop containing A, B, C and D, including the original panel borders and connecting arrows |
| [warmstart-mil.png](warmstart-mil.png) | Slice-attention MIL research schematic |

The label-fusion renderer first exports the four-panel A–D block on its own, then places that unchanged panel artwork between a separately typeset title/subtitle and evaluation/source footer. The PNG is high-resolution; the SVG keeps the surrounding text as vector text and embeds the panel crop at its native aspect ratio.

Regenerate all label-fusion figures with:

    python -m pip install "matplotlib>=3.8" "Pillow>=10"
    python docs/figures/render_label_fusion.py
