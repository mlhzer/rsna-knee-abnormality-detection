# Figures

Schematics for reviewers. They contain **no** medical images, study identifiers, competition CSVs, or model weights.

| File | Purpose |
| --- | --- |
| [original-vs-adapted.png](original-vs-adapted.png) | Contribution split vs selected scores |
| [label-fusion.png](label-fusion.png) | Original soft-label fusion pipeline |
| [warmstart-mil.png](warmstart-mil.png) | Original warm-start MIL sketch |

PNG is used in the README because GitHub Markdown often fails to display relative `.svg` embeds.  
Optional SVG sources remain alongside for editing. Regenerate PNGs with:

```bash
python docs/figures/_render_pngs.py
```
