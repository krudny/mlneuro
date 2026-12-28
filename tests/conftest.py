import copy
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pytest
import yaml

from fetal_mri_spina_bifida_xai.config import PreprocessingConfig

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

# Voxel size of the synthetic scans in mm: coarser than FeTA's 0.5 mm so that arrays stay tiny.
SYNTHETIC_SPACING = (2.0, 2.0, 2.0)
# Array shape of the synthetic scans in voxels.
SYNTHETIC_SHAPE = (24, 20, 16)
# Index ranges of the labelled blob (the "brain") along each axis; 8 x 6 x 4 voxels.
BLOB_SLICES = (slice(8, 16), slice(7, 13), slice(6, 10))
# Mean and std of the intensities drawn inside the blob; the background is a constant 3.
BLOB_MEAN, BLOB_STD, BACKGROUND = 100.0, 15.0, 3.0
# Settings for the synthetic scans: 2 mm in and out, so only the crop/pad changes the shape.
SYNTHETIC_PREPROCESSING = PreprocessingConfig(
    target_spacing_mm=(2.0, 2.0, 2.0),
    target_shape=(16, 16, 16),
    bbox_margin_mm=4.0,
    clip_percentiles=(0.5, 99.5),
)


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


# ------------------ synthetic volumes ----------------


@dataclass(frozen=True)
class SyntheticScan:
    """Paths of a synthetic image/segmentation pair written by :func:`write_scan`."""

    image: Path
    seg: Path


def write_scan(
    directory: Path,
    name: str,
    *,
    spacing: tuple[float, float, float] = SYNTHETIC_SPACING,
    shape: tuple[int, int, int] = SYNTHETIC_SHAPE,
    blob: tuple[slice, slice, slice] = BLOB_SLICES,
    flip_x: bool = False,
    seed: int = 0,
) -> SyntheticScan:
    """Write ``<name>_T2w.nii.gz`` and ``<name>_dseg.nii.gz``: a noisy blob on a flat background.

    The segmentation labels the blob with 3 (a FeTA-like tissue value) and is 0 elsewhere.

    Args:
        directory: Where to write the two files.
        name: Prefix of both file names.
        spacing: Voxel size in mm; it becomes the diagonal of the affine.
        shape: Array shape.
        blob: Index ranges of the blob in the stored array.
        flip_x: Store the x axis reversed (an LAS affine) with the data flipped to match, so the
            same physical blob is described in a different orientation.
        seed: Seed of the intensity noise.

    Returns:
        The two paths.
    """
    rng = np.random.default_rng(seed)
    image = np.full(shape, BACKGROUND, dtype=np.float32)
    seg = np.zeros(shape, dtype=np.uint8)
    blob_shape = tuple(s.stop - s.start for s in blob)
    image[blob] = rng.normal(BLOB_MEAN, BLOB_STD, size=blob_shape)
    seg[blob] = 3
    affine = np.diag([*spacing, 1.0])
    if flip_x:
        image, seg = image[::-1], seg[::-1]
        affine[0, 0] = -spacing[0]
        affine[0, 3] = spacing[0] * (shape[0] - 1)
    paths = SyntheticScan(directory / f"{name}_T2w.nii.gz", directory / f"{name}_dseg.nii.gz")
    nib.save(nib.Nifti1Image(np.ascontiguousarray(image), affine), paths.image)
    nib.save(nib.Nifti1Image(np.ascontiguousarray(seg), affine), paths.seg)
    return paths
