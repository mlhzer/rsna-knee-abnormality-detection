# Figures

Reviewer-facing scientific schematics. They contain **no** medical images, study identifiers, competition CSVs, or model weights.

| File | Purpose |
| --- | --- |
| [original-vs-adapted.png](original-vs-adapted.png) | Separates adapted scoring entries from original engineering work |
| [label-fusion.png](label-fusion.png) | Publication-style four-stage view of the implemented label-fusion method |
| [warmstart-mil.png](warmstart-mil.png) | Slice-attention MIL research schematic |

The label-fusion figure is generated from the editable Python drawing source [render_label_fusion.py](render_label_fusion.py). It exports a high-resolution PNG for the README and a vector SVG. Regenerate both with:

    pip install "matplotlib>=3.8"
    python docs/figures/render_label_fusion.py
