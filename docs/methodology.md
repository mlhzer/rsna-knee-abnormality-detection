# Methodology (original tooling)

This page describes **only** the original modules in this repository.  
It is **not** the pipeline that produced the selected 0.958 public / 0.942–0.943 private scores. Those came from adapted public Kaggle notebooks (see root README and `NOTICE`).

## Soft-label fusion

![Label-fusion pipeline schematic](figures/label-fusion.png)

```mermaid
flowchart TB
  A[Public LLM soft-label table A] --> Q[Score each source vs gold rows<br/>macro ROC-AUC]
  B[Public LLM soft-label table B] --> Q
  C[Public LLM soft-label table C] --> Q
  Q --> W[One source-level weight per source<br/>w_s = max(macro_AUC_s or 0.5, 1e-3)]
  W --> M[Reuse the same source weights for each finding<br/>weighted mean of finite source values]
  G[Gold-labelled train rows] --> H[Hard override fused values<br/>is_gold = 1, disagreement = 0]
  M --> H
  H --> F[fused_soft_labels.csv]
  H --> R[fusion_report.json<br/>weights + AUCs, no absolute paths]
```

Rules:

- Inputs are paths **you** supply (not shipped here)
- Each source gets one scalar weight from its aggregate macro-AUC across findings against gold-labelled rows.
- The weight is `max(macro_auc_vs_gold or 0.5, 1e-3)`: a missing or zero macro-AUC falls back to `0.5`, and the final weight has a `1e-3` floor.
- The same source-level weight is reused for each finding; each cell's weighted average uses only sources with a finite value.
- `label_disagreement` = mean per-finding std across sources
- Gold rows set `is_gold=1` and disagreement to `0` after the weighted scores and disagreement have been calculated.
- `fused_quality_vs_gold` is calculated **before** that override. It is still an in-sample diagnostic, not independent validation, because the same gold-labelled rows are used to estimate source weights.
- The output study-ID universe is the union of IDs present in the supplied source tables; a gold row absent from every source is not added to the output.


**Validation caveat.** Source weights are calibrated on the gold-labelled subset. The reported `fused_quality_vs_gold` is calculated before hard override to avoid a tautological score, but it remains an in-sample diagnostic because it uses the same gold rows as calibration. It is not a held-out validation result.

Synthetic walkthrough: [`examples/synthetic_fusion.md`](examples/synthetic_fusion.md)

## Warm-start trainer

![Warm-start MIL schematic](figures/warmstart-mil.png)

```mermaid
flowchart LR
  J[JPEG series you provide] --> S[Sample slices]
  S --> BB[Vision backbone]
  BB --> ATT[Slice attention pool]
  ATT --> H2[12-logit head]
  L[Fused soft labels] --> LOSS[BCEWithLogits]
  H2 --> LOSS
  G2[Gold rows] -.->|held out of train by default| GUARD[Post-hoc gold AUC guard]
```

Configurable via CLI / environment variables. Training extras (`torch`, `timm`, Pillow) are optional (`pip install -e ".[train]"`).

## What warm-start experiments taught

| Observation | Implication |
| --- | --- |
| Soft report labels are noisy on hard findings (e.g. Synovitis, Fracture) | Fusion + gold override helps training targets, but cannot invent clean supervision |
| Holding gold out of train avoided inflated “gold AUC” leakage | Guard metrics became trustworthy; earlier leaks looked better than they were |
| Low-weight rank blends of the warm-started reader into a 0.958 public stack tied or **fell** on the public LB | The public multi-reader ceiling was not moved by another correlated CoAtNet/ConvNeXt vote |
| Replacing the public CoAtNet arm with the warm-started checkpoint scored **worse** (public and private) | Under final-week data/time limits, the published upstream readers remained stronger than the warm-start |

So the warm-start path is shown here as **engineering + negative result**, not as the source of the selected scores.

## Selected scoring path (external)

The selected finals ran public multi-reader stacks on Kaggle (internet off). See `NOTICE` and the root README for upstream links and score receipts.
