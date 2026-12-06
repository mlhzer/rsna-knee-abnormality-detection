# Figures

Reviewer-facing schematics. They contain **no** medical images, study identifiers, competition CSVs, or model weights.

| File | Purpose |
| --- | --- |
| [original-vs-adapted.png](original-vs-adapted.png) | Separates adapted scoring entries from original engineering work |
| [label-fusion.png](label-fusion.png) | High-resolution methodology diagram, generated from the editable [label-fusion.svg](label-fusion.svg) |
| [warmstart-mil.png](warmstart-mil.png) | Slice-attention MIL research schematic |

The label-fusion SVG is the source of truth. To regenerate the PNGs, install the optional figures dependency and run:

    pip install -e ".[figures]"
    python docs/figures/_render_pngs.py

The label-fusion PNG is exported at 2,400 px wide for README display.
