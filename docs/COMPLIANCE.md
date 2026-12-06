# Compliance boundary

This **public GitHub repository** is a clean technical extract. It is designed for sharing on applications, interviews, and technical review without redistributing restricted competition assets.

## Included

- Original Python tooling for soft-label fusion and JPEG warm-start training
- Synthetic unit tests (no real study identifiers)
- Aggregate public/private scores from the Kaggle submissions API
- Links to public upstream notebooks used for scored adaptations
- Hand-authored SVG schematics (abstract pipelines only; no medical imagery)

## Excluded on purpose

| Asset | Why excluded |
| --- | --- |
| Competition train/test CSVs and study UIDs | Host / Kaggle data terms; privacy |
| MRI, DICOM, JPEG series, derived caches | Competition data; large medical imaging |
| Fused label tables and per-study predictions | Contain study identifiers |
| Model weights / checkpoints | Redistribution rights not established here |
| Third-party notebook source | Republishing copies is unnecessary; link instead |
| Internal strategy notes | Not needed for a clean public technical extract |

## Competition rules posture

- No hand-labeling of test studies
- No claim that this repo is an official RSNA or Kaggle release
- Scores are reported as public/private API values, not as a prize result or ranking title
- Upstream authors are credited by public notebook URL

If a host or Kaggle rule conflicts with sharing a specific artifact, that artifact stays out of this repository.
