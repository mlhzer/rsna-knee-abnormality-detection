# RSNA Knee Abnormality Detection

[![Tests](https://github.com/mlhzer/rsna-knee-abnormality-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/mlhzer/rsna-knee-abnormality-detection/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

Clean public GitHub repository for competition work on
[RSNA Knee Abnormality Detection](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection)
(Kaggle, 2026).

| | |
| --- | --- |
| **Competition work** | 15–21 October 2026 (scored submissions) |
| **Competition window** | 30 July 2026 → 22 October 2026 |
| **This public history** | Cleaned December 2026 |

Not an official RSNA or Kaggle repository.

---

## For reviewers (60 seconds)

| Question | Answer |
| --- | --- |
| What scored? | Two selected finals: **public 0.958**, **private 0.942 / 0.943** |
| Where is the scoring code? | Public Kaggle notebooks (linked below). Not copied into this repo. |
| What is original here? | Soft-label fusion + JPEG warm-start MIL tooling |
| Can I run tests with no MRI data? | **Yes** — `pip install -e . && pytest -q` |
| Can I rerun the 0.958 stack from this clone alone? | **No** — that stack needs Kaggle datasets/weights. Open the upstream notebooks on Kaggle. |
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
  subgraph kaggle [Easiest path to the scored stacks]
    U1[Upstream public notebooks] --> KG[Run on Kaggle GPU internet off]
    KG --> SUB[submission.csv]
    SUB --> SCR["Public 0.958 / Private 0.942–0.943"]
  end
  subgraph local [This repository]
    FUSE[Label fusion] --> WARM[JPEG warm-start MIL]
    WARM -.->|research blends only| SCR
    TEST[pytest synthetic tests] --> OK[No competition data required]
  end
```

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

Full guide: [`docs/QUICKSTART.md`](docs/QUICKSTART.md)

### B. Inspect / rerun the scored 0.958 stacks (Kaggle)

The selected finals were adaptations of public notebooks. The lowest-friction path is Kaggle itself (GPU, attached datasets, competition rules already enforced):

| Ref | Open on Kaggle |
| --- | --- |
| `57394636` | [goodpjw2008 — CoAtNet + R6 + 2.5D MIL](https://www.kaggle.com/code/goodpjw2008/rsna-knee-coatnet-r6-2-5d-mil-lb-0-958) |
| `57313017` | [heliosli — blend-mine](https://www.kaggle.com/code/heliosli/blend-mine-in-private-lb-luck-to-all-upvoters) (+ [S6fall weights](https://www.kaggle.com/datasets/nartaa/rsna-knee-s6fall-weights)) |

Step-by-step: [`docs/REPRODUCE_SCORES.md`](docs/REPRODUCE_SCORES.md)  
Attribution: [`NOTICE`](NOTICE)

### C. Run label fusion / warm-start (optional research)

Requires **your own** copies of allowed inputs (not shipped here):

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

## What is original in this repository

| Module | Role |
| --- | --- |
| `src/rsna_knee/fuse_llm_labels.py` | Reliability-weighted LLM soft-label fusion + gold hard-override |
| `src/rsna_knee/jpeg_utils.py` | Macro AUC, series selection, slice sampling |
| `src/rsna_knee/train_jpeg_warmstart.py` | Slice-attention MIL warm-start trainer |
| `src/rsna_knee/warmstart_plan.py` | Printed training recipe |

Warm-start blends using this trainer were scored in-competition; they did not beat the **0.958** public ceiling of the selected finals.

- Case study: [`docs/case-study.md`](docs/case-study.md)
- Methodology: [`docs/methodology.md`](docs/methodology.md)
- Compliance boundary: [`docs/COMPLIANCE.md`](docs/COMPLIANCE.md)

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
