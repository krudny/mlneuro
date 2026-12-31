import copy
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import yaml

from fetal_mri_spina_bifida_xai.cli import main
from fetal_mri_spina_bifida_xai.config import Config, PreprocessingConfig, load_config

# A complete, valid configuration; tests change one key of a copy to provoke one error.
VALID_CONFIG: dict[str, Any] = {
    "seed": 7,
    "paths": {
        "raw_dir": "data/raw",
        "participants_tsv": "data/participants.tsv",
        "metadata_overrides": "configs/metadata_overrides.csv",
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
    tilt_deg: float = 0.0,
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
        tilt_deg: Rotation of the voxel grid about the z axis, which makes the affine oblique.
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
    if tilt_deg:
        angle = np.radians(tilt_deg)
        rotation = np.eye(4)
        rotation[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        affine = rotation @ affine
    paths = SyntheticScan(directory / f"{name}_T2w.nii.gz", directory / f"{name}_dseg.nii.gz")
    nib.save(nib.Nifti1Image(np.ascontiguousarray(image), affine), paths.image)
    nib.save(nib.Nifti1Image(np.ascontiguousarray(seg), affine), paths.seg)
    return paths


def truncate_file(path: Path) -> None:
    """Cut a file to its first half: a gzip stream that ends early, as after an interrupted copy."""
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])


# ------------------ synthetic archive ----------------

# Name of the dataset folder inside the synthetic raw directory (the real one is feta_2.4).
DATASET_NAME = "feta_test"

# Header of the extended participants table; it ends with a tab, so the last column has no name.
EXTENDED_HEADER = "participant_id\tPathology\tGestational age\tSRR quality rating\t"

# The extended table of the synthetic cohort, one tuple per subject:
# (id, Pathology, GA in weeks, SRR rating, free text, reconstruction, archive GA).
# sub-004 has another pathology, sub-009 and sub-010 are listed but have no folder (like
# FeTA's sub-081..090), sub-003 has a GA that differs from the archive table (like sub-006).
COHORT: list[tuple[str, str, float, float, str, str, float]] = [
    ("sub-001", "Neurotypical", 28.0, 3.0, "", "mial", 28.0),
    ("sub-002", "Spina Bifida", 25.5, 2.33, "SB postop with heterotopia", "mial", 25.5),
    ("sub-003", "Spina Bifida", 24.9, 1.0, "SB preop", "irtk", 22.9),
    ("sub-004", "Pathological", 27.1, 3.0, "Unilateral VM", "irtk", 27.1),
    ("sub-005", "Spina Bifida", 26.0, 2.0, "SB", "mial", 26.0),
    ("sub-006", "Neurotypical", 30.1, 2.67, "", "irtk", 30.1),
    ("sub-007", "Spina Bifida", 21.5, 1.67, "", "mial", 21.5),
    ("sub-009", "Spina Bifida", 30.2, 2.0, "Testing data", "", 0.0),
    ("sub-010", "Neurotypical", 21.2, 2.0, "Testing data", "", 0.0),
]
# COHORT plus three subjects, so that each (label, reconstruction) stratum has at least two subjects
# and two-fold cross-validation is possible.
LARGER_COHORT = [
    *COHORT,
    ("sub-011", "Neurotypical", 27.0, 3.0, "", "mial", 27.0),
    ("sub-012", "Neurotypical", 31.2, 2.33, "", "irtk", 31.2),
    ("sub-013", "Spina Bifida", 23.5, 1.33, "", "irtk", 23.5),
]
# The subject whose voxel grid is tilted in the synthetic archive.
TILTED_SUBJECT = "sub-007"
# Sidecar content of a FeTA T2w file: a trailing comma makes it invalid JSON, as in the real files.
SIDECAR_WITH_TRAILING_COMMA = '{\n\t"Modality": "MR",\n\t"Manufacturer": "GE",\n}\n'


def write_extended_table(
    path: Path, cohort: list[tuple[str, str, float, float, str, str, float]]
) -> None:
    """Write the extended participants table in the real layout (tab at the end of every line)."""
    lines = [EXTENDED_HEADER]
    lines += [f"{i}\t{p}\t{ga}\t{srr}\t{text}" for i, p, ga, srr, text, _, _ in cohort]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_archive(
    raw_dir: Path, cohort: list[tuple[str, str, float, float, str, str, float]] = COHORT
) -> Path:
    """Write a synthetic archive and its extended table; return the extended table's path.

    Creates ``raw_dir/feta_test`` with the archive's own ``participants.tsv`` and, for every subject
    of :data:`COHORT` with a reconstruction, a T2w/dseg pair plus a sidecar with a trailing comma.
    """
    dataset = raw_dir / DATASET_NAME
    dataset.mkdir(parents=True)
    archived = [row for row in cohort if row[5]]
    archive_lines = ["participant_id\tPathology\tGestational age"]
    for subject, pathology, _, _, _, _, archive_ga in archived:
        group = "Neurotypical" if pathology == "Neurotypical" else "Pathological"
        archive_lines.append(f"{subject}\t{group}\t{archive_ga}")
    (dataset / "participants.tsv").write_text("\n".join(archive_lines) + "\n", encoding="utf-8")
    for subject, _, _, _, _, recon, _ in archived:
        anat = dataset / subject / "anat"
        anat.mkdir(parents=True)
        tilt = 20.0 if subject == TILTED_SUBJECT else 0.0
        write_scan(anat, f"{subject}_rec-{recon}", tilt_deg=tilt)
        (anat / f"{subject}_rec-{recon}_T2w.json").write_text(SIDECAR_WITH_TRAILING_COMMA)
    extended = raw_dir.parent / "participants.tsv"
    write_extended_table(extended, cohort)
    return extended


@pytest.fixture
def archive(tmp_path: Path) -> tuple[Path, Path]:
    """A synthetic archive: returns (raw_dir, path of the extended participants table)."""
    raw_dir = tmp_path / "raw"
    extended = write_archive(raw_dir)
    return raw_dir, extended


# ------------------ labels tables ----------------

# Subjects per (label, recon_method) in the synthetic labels table: the real cohort's counts
# (31 neurotypical, 31 spina bifida; only 6 spina bifida subjects are irtk).
STRATUM_COUNTS = {(0, "mial"): 15, (0, "irtk"): 16, (1, "mial"): 25, (1, "irtk"): 6}


def _scan_path(number: int, method: str, kind: str) -> str:
    """The labels.csv-style path of a synthetic subject's scan."""
    subject = f"sub-{number:03d}"
    return f"{DATASET_NAME}/{subject}/anat/{subject}_rec-{method}_{kind}.nii.gz"


def make_labels_table(counts: dict[tuple[int, str], int] | None = None) -> pd.DataFrame:
    """Build a labels table (the columns folds and features need) with known counts per stratum.

    Gestational age cycles through 21..34 weeks and SRR quality through 1.0..3.0 in steps of 0.5,
    so every stratum has a spread of both.

    Args:
        counts: Subjects per (label, recon_method); defaults to :data:`STRATUM_COUNTS`.

    Returns:
        One row per subject, ids ``sub-001``, ``sub-002``, ... in stratum order.
    """
    rows = []
    for (label, method), count in (STRATUM_COUNTS if counts is None else counts).items():
        for _ in range(count):
            number = len(rows) + 1
            rows.append(
                {
                    "subject_id": f"sub-{number:03d}",
                    "label": label,
                    "label_name": "spina_bifida" if label else "neurotypical",
                    "recon_method": method,
                    "gestational_age_weeks": 21.0 + (number * 3) % 14,
                    "srr_quality": 1.0 + 0.5 * (number % 5),
                    "image_path": _scan_path(number, method, "T2w"),
                    "seg_path": _scan_path(number, method, "dseg"),
                }
            )
    return pd.DataFrame(rows)


# ------------------ command line workspace ----------------


@pytest.fixture
def workspace(tmp_path: Path, write_config: Callable[[dict[str, Any]], Path]) -> Path:
    """Write the synthetic archive and a config whose every path lies in ``tmp_path``.

    Uses :data:`LARGER_COHORT`, the synthetic preprocessing settings and 2 x 2 cross-validation.

    Returns:
        The path of the config file, to pass as ``--config``.
    """
    write_archive(tmp_path / "raw", LARGER_COHORT)
    overrides = tmp_path / "overrides.csv"
    overrides.write_text("subject_id,field,value,source\n")
    paths = {
        "raw_dir": tmp_path / "raw",
        "participants_tsv": tmp_path / "participants.tsv",
        "metadata_overrides": overrides,
        "processed_dir": tmp_path / "processed",
        "labels_csv": tmp_path / "out" / "labels.csv",
        "folds_csv": tmp_path / "out" / "folds.csv",
        "features_csv": tmp_path / "out" / "features.csv",
        "reports_dir": tmp_path / "reports",
    }
    return write_config(
        {
            **VALID_CONFIG,
            "seed": 42,
            "paths": {name: str(path) for name, path in paths.items()},
            "preprocessing": {
                "target_spacing_mm": list(SYNTHETIC_PREPROCESSING.target_spacing_mm),
                "target_shape": list(SYNTHETIC_PREPROCESSING.target_shape),
                "bbox_margin_mm": SYNTHETIC_PREPROCESSING.bbox_margin_mm,
                "clip_percentiles": list(SYNTHETIC_PREPROCESSING.clip_percentiles),
            },
            "cv": {"n_folds": 2, "n_repeats": 2},
        }
    )


@pytest.fixture
def prepared(workspace: Path) -> Path:
    """The workspace after ``fmri all``: labels, cache, folds and features exist."""
    assert main(["all", "--config", str(workspace)]) == 0
    return workspace


@pytest.fixture
def prepared_config(prepared: Path) -> Config:
    """The loaded configuration of the prepared workspace."""
    return load_config(prepared)
