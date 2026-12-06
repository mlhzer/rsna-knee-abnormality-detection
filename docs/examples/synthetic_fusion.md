# Synthetic fusion example

No competition study IDs. These tables match the shapes expected by
`python -m rsna_knee.fuse_llm_labels`.

## Inputs (toy)

**`train.csv`** (two gold rows; other findings omitted for brevity — full runs use all 12 labels):

| StudyInstanceUID | ACL | MCL | … | Fracture | is conceptually gold |
| --- | ---: | ---: | --- | ---: | --- |
| STUDY_SYNTH_0000 | 1.0 | 0.0 | … | 0.0 | yes (all 12 labels present) |
| STUDY_SYNTH_0001 | 0.0 | 1.0 | … | 1.0 | yes |
| STUDY_SYNTH_0002 |  |  | … |  | no (soft-label only) |

**`source_a.csv`** (LLM soft labels — closer to gold on the gold rows):

| StudyInstanceUID | ACL | … |
| --- | ---: | --- |
| STUDY_SYNTH_0000 | 0.95 | … |
| STUDY_SYNTH_0001 | 0.05 | … |
| STUDY_SYNTH_0002 | 0.40 | … |

**`source_b.csv`** (weaker vs gold):

| StudyInstanceUID | ACL | … |
| --- | ---: | --- |
| STUDY_SYNTH_0000 | 0.20 | … |
| STUDY_SYNTH_0001 | 0.80 | … |
| STUDY_SYNTH_0002 | 0.60 | … |

## Command

```bash
python -m rsna_knee.fuse_llm_labels \
  --train-csv train.csv \
  --source source_a source_a.csv \
  --source source_b source_b.csv \
  --out-dir out/
```

## Outputs

**`out/fused_soft_labels.csv`** (illustrative):

| StudyInstanceUID | ACL | … | label_disagreement | is_gold |
| --- | ---: | --- | ---: | ---: |
| STUDY_SYNTH_0000 | **1.0** | … | **0.0** | 1 |
| STUDY_SYNTH_0001 | **0.0** | … | **0.0** | 1 |
| STUDY_SYNTH_0002 | ~0.48 | … | >0 | 0 |

Gold rows are hard-overridden. Soft rows are a reliability-weighted mean;  
`source_a` gets a higher weight when it scores better vs gold.

**`out/fusion_report.json`** (shape):

```json
{
  "n_studies": 3,
  "n_gold": 2,
  "source_weights": { "source_a": 0.91, "source_b": 0.72 },
  "fused_quality_vs_gold": { "macro": 1.0 },
  "fused_quality_stage": "pre_gold_override_in_sample",
  "output": "fused_soft_labels.csv"
}
```

Absolute machine paths are never written into the report.

The unit tests in `tests/test_fuse_llm_labels.py` exercise this behaviour on synthetic frames end-to-end.

**Interpretation:** this AUC is computed from the weighted predictions before gold hard-override. It remains an in-sample diagnostic because the same gold rows determine source weights; do not cite it as independent validation.
