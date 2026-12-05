"""Documented warm-start recipe (CPU helper; does not train or download data).

This describes the intended fine-tune setup used during the competition.
It prints a JSON plan. It does not download DICOMs or start GPU training.
"""

from __future__ import annotations

import json

PLAN = {
    "goal": "Private reader that can be rank-blended into a strong public base stack",
    "not_doing": [
        "Train from scratch on raw multi-hundred-GB DICOM locally",
        "Use private non-public data",
        "Hand-label test studies",
    ],
    "data": {
        "images": "Public preprocessed JPEG knee series (e.g. alenic JPEG 224x224 on Kaggle)",
        "labels": "Fused soft labels produced by fuse_llm_labels (not shipped here)",
        "gold_override": "Applied via is_gold column when present",
    },
    "model": {
        "init": "Public vision backbone (ConvNeXt / CoAtNet family)",
        "task": "12-logit multi-label study classifier with slice attention (MIL)",
        "loss": "BCEWithLogits with mild upweight on harder findings",
        "epochs": "Several warm-start epochs with early stopping",
    },
    "validation": {
        "scheme": "Hold out a soft-label validation split",
        "guard": "Report gold-row AUC as a guard; do not select solely on it",
    },
    "submit_integration": {
        "method": "Low-weight percentile-rank blend into a stronger public stack",
        "note": "Own reader alone did not beat the public 0.958 ceiling in scored runs",
    },
}


def main() -> None:
    print(json.dumps(PLAN, indent=2))


if __name__ == "__main__":
    main()
