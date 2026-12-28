"""Tissue volumes from the FeTA segmentation: a strong, simple baseline and a sanity check.

The label numbering is the one of ``dseg.tsv`` in the archive (checked by a ``real_data`` test).
Volumes are counted on the native segmentation, so no resampling changes them.
"""

import math
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from .labels import resolve_path
from .preprocessing import load_volume

# Segmentation value -> short name, as in dseg.tsv of FeTA 2.4 (value 0 is the background).
TISSUES = {1: "csf", 2: "gm", 3: "wm", 4: "lv", 5: "cbm", 6: "sgm", 7: "bs"}

VOLUME_COLUMNS = [f"vol_mm3_{name}" for name in TISSUES.values()]
FRACTION_COLUMNS = [f"frac_{name}" for name in TISSUES.values()]
FEATURE_COLUMNS = [
    "subject_id",
    *VOLUME_COLUMNS,
    "total_mm3",
    *FRACTION_COLUMNS,
    "ratio_lv_cbm",
]


def tissue_volumes(seg: npt.NDArray[np.number], voxel_mm3: float) -> dict[str, float]:
    """Volumes of the seven tissues of one segmentation.

    The total is the volume of all labelled voxels (labels 1-7, extra-axial CSF included), the
    denominator of the fractions.

    Args:
        seg: 3D segmentation with integer values 0-7.
        voxel_mm3: Volume of one voxel in mm^3.

    Returns:
        ``vol_mm3_<tissue>`` and ``frac_<tissue>`` for every tissue, ``total_mm3`` and
        ``ratio_lv_cbm`` (lateral ventricles over cerebellum; NaN if the cerebellum is empty).

    Raises:
        ValueError: If the segmentation has a value outside 0-7 or no labelled voxel.
    """
    values = np.rint(np.asarray(seg)).astype(np.int64)
    present = set(np.unique(values).tolist())
    unexpected = sorted(present - {0, *TISSUES})
    if unexpected:
        raise ValueError(f"Segmentation has unexpected label values: {unexpected}")
    counts = {name: int((values == value).sum()) for value, name in TISSUES.items()}
    total_voxels = sum(counts.values())
    if total_voxels == 0:
        raise ValueError("Segmentation has no labelled voxel")
    result: dict[str, float] = {f"vol_mm3_{name}": n * voxel_mm3 for name, n in counts.items()}
    result["total_mm3"] = total_voxels * voxel_mm3
    result.update({f"frac_{name}": n / total_voxels for name, n in counts.items()})
    result["ratio_lv_cbm"] = counts["lv"] / counts["cbm"] if counts["cbm"] else math.nan
    return result


def compute_features(labels: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    """Compute :func:`tissue_volumes` for every subject of a labels table.

    The voxel volume comes from the segmentation's own affine (the absolute determinant of its
    3 x 3 part), so a tilted or anisotropic grid is handled.

    Args:
        labels: A labels table with ``subject_id`` and ``seg_path``.
        raw_dir: The folder ``seg_path`` is relative to.

    Returns:
        One row per subject with the columns :data:`FEATURE_COLUMNS`.

    Raises:
        FileNotFoundError: If a segmentation is missing; the message names the file.
        ValueError: See :func:`tissue_volumes`; the message names the subject.
    """
    rows = []
    for subject, seg_path in zip(labels["subject_id"], labels["seg_path"], strict=True):
        segmentation = load_volume(resolve_path(raw_dir, str(seg_path)))
        voxel_mm3 = float(
            abs(np.linalg.det(np.asarray(segmentation.header.get_best_affine())[:3, :3]))
        )
        try:
            volumes = tissue_volumes(np.asanyarray(segmentation.dataobj), voxel_mm3)
        except ValueError as error:
            raise ValueError(f"{subject}: {error}") from error
        rows.append({"subject_id": str(subject), **volumes})
    return pd.DataFrame(rows, columns=pd.Index(FEATURE_COLUMNS))
