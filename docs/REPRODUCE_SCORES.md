# Reproducing the scored submissions

## Honest constraint

The two selected finals were **public Kaggle notebook stacks** (with attached datasets and weights).  
Those notebooks and weights are **not** copied into this GitHub repository (compliance).

So the easy path is **not** `git clone && python train.py`.  
The easy path is **open the upstream notebook on Kaggle** and run it under competition rules.

## Selected finals

| Ref | Public | Private | Upstream |
| --- | ---: | ---: | --- |
| `57394636` | 0.958 | 0.942 | [goodpjw2008/rsna-knee-coatnet-r6-2-5d-mil-lb-0-958](https://www.kaggle.com/code/goodpjw2008/rsna-knee-coatnet-r6-2-5d-mil-lb-0-958) — at submit time the scored notebook matched this source **byte-for-byte** |
| `57313017` | 0.958 | 0.943 | [heliosli/blend-mine-in-private-lb-luck-to-all-upvoters](https://www.kaggle.com/code/heliosli/blend-mine-in-private-lb-luck-to-all-upvoters) with a low-weight [nartaa S6fall](https://www.kaggle.com/datasets/nartaa/rsna-knee-s6fall-weights) arm |

API receipt: [`../evidence/submissions/kaggle-selected-finals-2026-12-05.json`](../evidence/submissions/kaggle-selected-finals-2026-12-05.json)

## Lowest-friction steps (on Kaggle)

1. Sign in to Kaggle and accept the competition rules for  
   [RSNA Knee Abnormality Detection](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection).
2. Open the upstream notebook link above.
3. Ensure the notebook’s listed datasets are attached (Kaggle UI).
4. Set **GPU on**, **internet off** (code-competition style).
5. Run all cells. Runtime can take multiple hours (within the competition notebook limit).
6. Submit the produced `submission.csv` from the notebook output if you are an eligible competitor.

No local GPU toolkit install is required for this path.

## Why this repository still exists

- Document scores and provenance clearly for applications / review
- Publish **original** fusion + warm-start code with tests
- Keep competition data and third-party notebook bytes out of public GitHub

See [`COMPLIANCE.md`](COMPLIANCE.md).
