# Quick start

## Goal

Prove the original tooling in this repository works **without** competition MRI data, weights, or a Kaggle account.

## Requirements

- Python 3.11+ recommended (3.10+ supported)
- ~50 MB for dependencies (numpy, pandas, scikit-learn, pytest)

No GPU. No Docker required for tests.

## Install and test

```bash
git clone https://github.com/mlhzer/rsna-knee-abnormality-detection.git
cd rsna-knee-abnormality-detection
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q
```

You should see all tests pass. Tests use **synthetic** study IDs only (`STUDY_SYNTH_…`).

## Optional: print the warm-start recipe

```bash
python -m rsna_knee.warmstart_plan
```

## Optional: training stack

Only needed if you will run `train_jpeg_warmstart.py` against data **you** provide:

```bash
pip install -e ".[train]"
```

## What this does *not* do

- It does not download RSNA / Kaggle data
- It does not reproduce the 0.958 scored notebooks locally out of the box  
  → see [`REPRODUCE_SCORES.md`](REPRODUCE_SCORES.md)
