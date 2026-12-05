# Methodology (original tooling)

## Soft-label fusion

```text
public LLM label table A ──┐
public LLM label table B ──┼──► weight by gold-row macro AUC ──► fused soft labels
public LLM label table C ──┘                │
                                            ▼
                              gold rows hard-override fused values
```

- Inputs are paths you supply (not shipped in this repository)
- Weights are `max(macro_auc_vs_gold, ε)` per source
- Per-cell average uses only sources that have a finite value
- `label_disagreement` is the mean per-finding std across sources
- Gold rows set `is_gold=1` and disagreement to 0

## Warm-start trainer

```text
JPEG series ──► sample slices ──► backbone features ──► attention pool ──► 12 logits
soft labels ──► BCEWithLogits (mild upweight on harder findings)
gold rows held out of train by default; gold AUC is a post-hoc guard
```

Configurable via CLI / environment variables. Training extras (`torch`, `timm`, Pillow) are optional.

## Selected scoring path (external)

The selected finals ran public multi-reader stacks on Kaggle (internet off). See `NOTICE` and the root README for upstream links and score receipts.
