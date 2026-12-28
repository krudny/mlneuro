import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

# A complete, valid configuration; tests change one key of a copy to provoke one error.
VALID_CONFIG: dict[str, Any] = {
    "seed": 7,
    "paths": {
        "raw_dir": "data/raw",
        "participants_tsv": "data/participants.tsv",
        "processed_dir": "data/processed",
        "labels_csv": "data/labels.csv",
        "folds_csv": "data/folds.csv",
        "features_csv": "data/features.csv",
        "reports_dir": "reports",
    },
    "preprocessing": {
        "target_spacing_mm": [2.0, 2.0, 2.0],
        "target_shape": [64, 64, 64],
        "bbox_margin_mm": 4.0,
        "clip_percentiles": [1.0, 99.0],
    },
    "cv": {"n_folds": 5, "n_repeats": 3},
}


# ------------------ config ----------------


@pytest.fixture
def write_config(tmp_path: Path) -> Callable[[dict[str, Any]], Path]:
    """Return a function that dumps a config dict to a YAML file in ``tmp_path``."""

    def write(content: dict[str, Any]) -> Path:
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(content), encoding="utf-8")
        return path

    return write


@pytest.fixture
def config_dict() -> dict[str, Any]:
    """A fresh deep copy of ``VALID_CONFIG`` that a test may modify."""
    return copy.deepcopy(VALID_CONFIG)
