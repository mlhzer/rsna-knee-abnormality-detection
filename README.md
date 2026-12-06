# RSNA Knee Abnormality Detection

[![Tests](https://github.com/mlhzer/rsna-knee-abnormality-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/mlhzer/rsna-knee-abnormality-detection/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

Participant research and engineering repository documenting my work in the official 2026 [RSNA Knee Abnormality Detection Kaggle competition](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection).

Participant: Mohamed El Houazer.

| | |
| --- | --- |
| **Competition work** | 15–21 October 2026 (scored submissions) |
| **Competition window** | 30 July 2026 → 22 October 2026 |
| **This public history** | Cleaned December 2026 |

This is an independently maintained participant repository, not an official RSNA or Kaggle publication.

[Official competition](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection).

---

## Original vs adapted (critical)

| | **Adapted — produced the selected scores** | **Original — in this repository** |
| --- | --- | --- |
| Role | Public Kaggle multi-reader notebooks run offline on GPU | Soft-label fusion + JPEG warm-start MIL tooling |
| Selected public / private | **0.958** / **0.942–0.943** | Did **not** beat that ceiling in scored blends |
| Code location | Linked upstream only ([`NOTICE`](NOTICE)) | [`src/rsna_knee/`](src/rsna_knee/) + tests |
| What to cite for the numbers | Upstream notebook authors + this entry’s Kaggle refs | This repo’s engineering + negative warm-start result |

The leaderboard numbers below measure the **adapted** stacks.  
The modules in `src/` are genuine ML engineering; they are **not** what those numbers came from.

![Original versus adapted contributions](docs/figures/original-vs-adapted.png)

---

## For reviewers (60 seconds)

| Question | Answer |
| --- | --- |
| What scored? | Two selected finals: **public 0.958**, **private 0.942 / 0.943** |
| Did original fusion / warm-start produce those scores? | **No** — adapted public notebooks did |
| Where is the scoring code? | Public Kaggle notebooks (linked below). Not copied into this repo. |
| What is original here? | Reliability-weighted label fusion, gold override, slice-attention warm-start |
| Can I run tests with no MRI data? | **Yes** — `pip install -e . && pytest -q` |
| Can I rerun the 0.958 stack from this clone alone? | **No** — open the upstream notebooks on Kaggle |
| Is competition data here? | **No** |

---

## Results (selected finals)

Values are exactly what the Kaggle submissions API returned on **5 December 2026**.  
**Private** = hidden-test score. Not a prize title. Not a final-rank claim.

| Ref | Submitted (UTC) | Public | Private | What ran |
| --- | --- | ---: | ---: | --- |
| [`57394636`](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection) | 2026-10-19 | **0.958** | 0.942 | Public CoAtNet + R6 + 2.5D MIL recipe |
| [`57313017`](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection) | 2026-10-17 | **0.958** | **0.943** | Public blend-mine stack + low-weight S6fall |

Receipt: [`evidence/submissions/kaggle-selected-finals-2026-12-05.json`](evidence/submissions/kaggle-selected-finals-2026-12-05.json)

```mermaid
flowchart TB
  subgraph adapted [Adapted path — selected scores]
    U1[Upstream public notebooks] --> KG[Kaggle GPU internet off]
    KG --> SUB[submission.csv]
    SUB --> SCR["Public 0.958 / Private 0.942–0.943"]
  end
  subgraph original [Original path — this repository]
    FUSE[Label fusion] --> WARM[JPEG warm-start MIL]
    WARM -.->|scored research blends; did not beat 0.958| SCR
    TEST[pytest on synthetic data] --> OK[No competition data required]
  end
```

---

## Label-fusion methodology (original)

Each source receives one scalar weight from its aggregate macro-AUC against the fully labelled training rows. A missing or zero macro-AUC uses a 0.5 fallback, the weight is floored at 1e-3, and that same source-level weight is reused for all 12 findings. Per-study fusion uses only finite source predictions; if none are available for a finding, the score defaults to 0.5. Gold-labelled rows then hard-override the fused values. The reported pre-override gold AUC is an in-sample diagnostic—not independent validation—because those same gold rows calibrate the source weights.

![Label-fusion pipeline schematic](docs/figures/label-fusion.png)

Mermaid twin + rules: [`docs/methodology.md`](docs/methodology.md)  
Synthetic input / output walkthrough: [`docs/examples/synthetic_fusion.md`](docs/examples/synthetic_fusion.md)

---

## What warm-start taught (why it did not beat the baselines)

![Warm-start MIL schematic](docs/figures/warmstart-mil.png)

1. Soft report labels remain noisy on hard findings; fusion helps targets but does not create a stronger reader overnight.
2. Another same-family vision vote into a mature public ensemble was correlated — low-weight blends tied; replacement hurt on public and private.
3. Final-week JPEG warm-start could not match the training depth behind the public 0.958 notebooks.
4. Correct finals choice: strongest reproducible public stacks (with diversity), not the warm-start research arm.

Narrative: [`docs/case-study.md`](docs/case-study.md) · All figures: [`docs/figures/`](docs/figures/)

---

## How to use this repository

### A. Verify the original tooling (local, no competition data)

```bash
git clone https://github.com/mlhzer/rsna-knee-abnormality-detection.git
cd rsna-knee-abnormality-detection
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q
```

Expected: all tests pass. No MRI, no Kaggle login, no weights.  
Guide: [`docs/QUICKSTART.md`](docs/QUICKSTART.md)

### B. Inspect / rerun the scored 0.958 stacks (Kaggle)

| Ref | Open on Kaggle |
| --- | --- |
| `57394636` | [goodpjw2008 — CoAtNet + R6 + 2.5D MIL](https://www.kaggle.com/code/goodpjw2008/rsna-knee-coatnet-r6-2-5d-mil-lb-0-958) |
| `57313017` | [heliosli — blend-mine](https://www.kaggle.com/code/heliosli/blend-mine-in-private-lb-luck-to-all-upvoters) (+ [S6fall weights](https://www.kaggle.com/datasets/nartaa/rsna-knee-s6fall-weights)) |

Steps: [`docs/REPRODUCE_SCORES.md`](docs/REPRODUCE_SCORES.md) · Attribution: [`NOTICE`](NOTICE)

### C. Run label fusion / warm-start (optional research)

Requires **your own** allowed inputs (not shipped here):

```bash
python -m rsna_knee.fuse_llm_labels \
  --train-csv /path/to/train.csv \
  --source source_a /path/to/labels_a.csv \
  --source source_b /path/to/labels_b.csv \
  --out-dir /path/to/output

python -m rsna_knee.warmstart_plan
# training extras: pip install -e ".[train]"
```

---

## Original modules in this repository

| Module | Role |
| --- | --- |
| `src/rsna_knee/fuse_llm_labels.py` | Reliability-weighted LLM soft-label fusion + gold hard-override |
| `src/rsna_knee/jpeg_utils.py` | Macro AUC, series selection, slice sampling |
| `src/rsna_knee/train_jpeg_warmstart.py` | Slice-attention MIL warm-start trainer |
| `src/rsna_knee/warmstart_plan.py` | Printed training recipe |

Docs index: [`docs/README.md`](docs/README.md) · Compliance: [`docs/COMPLIANCE.md`](docs/COMPLIANCE.md)

---

## Explicitly excluded from this public repository

| Excluded | Why |
| --- | --- |
| Competition CSVs, study IDs, fused label tables | Host / privacy terms |
| MRI / DICOM / derived images | Competition data |
| Model weights / checkpoints | Redistribution rights not established here |
| Third-party notebook source | Linked instead of republished |
| Credentials, machine paths, internal strategy notes | Not for public review |

---

## License

[`LICENSE`](LICENSE) — MIT for **original code in this repository only**.  
Does not relicense competition data or other people’s notebooks, datasets, or weights.
