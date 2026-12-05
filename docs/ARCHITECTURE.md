# Architecture

## Scoring path used for the selected finals

```text
Knee MRI study (on Kaggle)
        │
        ├─► Public CoAtNet / Raptor-style reader(s)
        ├─► Public ConvNeXt / R6-style reader(s)
        └─► Optional extra family (e.g. S6fall) at low rank weight
                │
                ▼
        Percentile-rank blend (per finding)
                │
                ▼
        submission.csv  ──►  public LB (~30%) / private LB (~70%)
```

Exact notebook wiring lives in the upstream Kaggle sources listed in `NOTICE`.

## Original tooling in this repository

```text
Public LLM soft-label tables ──┐
                               ├──► reliability weights vs gold rows ──► fused soft labels
Gold-labelled train rows ──────┘         │
                                         ▼
                              JPEG series sampler
                                         │
                                         ▼
                              backbone + slice attention (MIL)
                                         │
                                         ▼
                              12-logit multi-label head
```

This research path was used for warm-start experiments. It is separate from the
selected 0.958 public notebooks.
