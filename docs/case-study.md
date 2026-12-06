# Case study

## Timeline (competition work vs this GitHub repository)

| Milestone | Date |
| --- | --- |
| Competition open | 30 July 2026 |
| Scored submissions for this entry | 15–21 October 2026 |
| Final submission deadline | 22 October 2026, 23:59 UTC |
| Private scores via API (recorded here) | 5 December 2026 |
| Public clean history on this repository | December 2026 |

Scored work happened in October 2026. Sensitive competition assets stay out of this public GitHub repository; upstream scoring notebooks are linked.

## Original vs adapted (read this first)

| | Original in this repo | Adapted (selected finals) |
| --- | --- | --- |
| What | Label fusion + JPEG warm-start MIL | Public multi-reader Kaggle notebooks |
| Produced the selected 0.958 / 0.943? | **No** | **Yes** |
| Where to look | `src/rsna_knee/`, tests, methodology | Upstream links in `NOTICE` / README |

Do not treat the selected leaderboard numbers as proof that the warm-start trainer won. They measure the adapted stacks.

![Original versus adapted contributions](figures/original-vs-adapted.svg)

## Problem

Detect twelve clinically important knee abnormalities from multi-series MRI.  
Metric: macro-averaged ROC AUC over the twelve findings.  
Only 58 of 4,407 training studies carry expert gold labels; the rest rely on report-derived soft labels.

## What was built here (original)

1. **Label fusion** — reliability-weighted average of public LLM report-label tables, with hard override from gold rows.
2. **JPEG warm-start trainer** — slice-attention MIL on public preprocessed JPEGs, gold held out of training by default, gold-row AUC used as a guard.

Neither module is the selected scoring notebook.

## What was adapted (selected finals)

| Ref | Public | Private | Upstream |
| --- | ---: | ---: | --- |
| 57394636 | 0.958 | 0.942 | Public CoAtNet + R6 + 2.5D MIL notebook ([link](https://www.kaggle.com/code/goodpjw2008/rsna-knee-coatnet-r6-2-5d-mil-lb-0-958)); source matched that notebook byte-for-byte |
| 57313017 | 0.958 | 0.943 | Public blend-mine stack ([link](https://www.kaggle.com/code/heliosli/blend-mine-in-private-lb-luck-to-all-upvoters)) + low-weight S6fall arm |

Notebooks and weights are linked, not republished.

## Validation

- Fusion quality vs gold rows (per-source and fused macro AUC)
- Warm-start: soft-label validation split + gold-row guard
- Offline Kaggle scoring (internet off, runtime limit). Same-family low-weight blends tied near 0.958 public; replacing the public CoAtNet arm with the warm-started reader scored lower on public and private

## Results (selected pair)

| | Public | Private |
| --- | ---: | ---: |
| Selected A (`57394636`) | 0.958 | 0.942 |
| Selected B (`57313017`) | 0.958 | 0.943 |

These are API scores for the selected submissions. They are not a prize claim.

## Warm-start lessons (why it did not beat 0.958)

1. **Supervision ceiling.** Soft labels from reports disagree with gold on hard findings. Fusion improves targets; it does not create a private reader stronger than mature public stacks overnight.
2. **Correlation.** Blending another same-family vision reader into an already strong CoAtNet + ConvNeXt ensemble added little new signal; mid-weight or replacement blends hurt.
3. **Time / data.** Final-week JPEG warm-start could not match the training recipe and weight quality behind the public 0.958 notebooks.
4. **Selection honesty.** The correct finals choice was the strongest reproducible public stacks (with diversity between the two slots), not the warm-start research arm.

## Broader lessons

- Public reproducible stacks clustered near **0.958** public for this entry’s selected pair; private landed near **0.942–0.943**
- Family diversity matters more than another copy of the same CoAtNet/Raptor blend
- Gold hard-override is necessary but small (58 studies)
- Publishing negative results (warm-start did not lift) is part of rigorous ML engineering
