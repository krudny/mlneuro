"""Do the predictions depend on something other than anatomy?"""

from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import ndimage

from ..data.preprocessing import Array
from .metrics import classification_metrics

MaskMode = Literal["dilated", "bbox"]

# 5 voxels are 5 mm at the configured spacing.
DILATION_VOXELS = 5


def _per_subject(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """One row per subject, the probability averaged over the repeats."""
    columns = {c: "first" for c in predictions_df.columns if c not in ("subject_id", "prob")}
    return predictions_df.groupby("subject_id", as_index=False).agg({**columns, "prob": "mean"})


def stratified_auc(predictions_df: pd.DataFrame, column: str) -> pd.DataFrame:
    """ROC-AUC inside subgroups.

    ``gestational_age_weeks`` is split at the median into ``young`` (at or below) and ``old``.
    ``surgery_status`` exists only for spina bifida, so each status is compared with all
    neurotypical subjects.

    Args:
        predictions_df: ``subject_id, label, prob`` and ``column``.
        column: ``recon_method``, ``gestational_age_weeks`` or ``surgery_status``.

    Returns:
        ``group, n, n_positive, roc_auc``; NaN where a group has one class.
    """
    table = _per_subject(predictions_df)
    if column == "gestational_age_weeks":
        median = table[column].median()
        groups = pd.Series(np.where(table[column] <= median, "young", "old"), index=table.index)
    else:
        groups = table[column]
    controls = groups == "none"
    rows = []
    for name in sorted(set(groups) - {"none"}):
        part = table[(groups == name) | controls]
        rows.append(
            {
                "group": name,
                "n": len(part),
                "n_positive": int((part["label"] == 1).to_numpy().sum()),
                "roc_auc": classification_metrics(part["label"], part["prob"])["roc_auc"],
            }
        )
    return pd.DataFrame(rows, columns=pd.Index(["group", "n", "n_positive", "roc_auc"]))


def sensitivity_checks(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """Metrics with and without the subjects that have a data problem.

    Args:
        predictions_df: ``subject_id, label, prob, qc_flag, ga_conflict``.

    Returns:
        One row per subset (``all``, ``no_oblique``, ``no_ga_conflict``) with ``n`` and the
        metrics of :func:`classification_metrics`.
    """
    table = _per_subject(predictions_df)
    subsets = {
        "all": table,
        "no_oblique": table[table["qc_flag"] != "oblique_affine"],
        "no_ga_conflict": table[~table["ga_conflict"].astype(bool)],
    }
    return pd.DataFrame(
        [
            {"check": name, "n": len(part), **classification_metrics(part["label"], part["prob"])}
            for name, part in subsets.items()
        ]
    )


def dilate_or_bbox_mask(mask: Array, mode: MaskMode) -> npt.NDArray[np.uint8]:
    """Hide the outline of the manual segmentation.

    Args:
        mask: 3D brain mask.
        mode: ``dilated`` grows the mask, ``bbox`` fills its bounding box.

    Returns:
        The new 0/1 mask.

    Raises:
        ValueError: If the mode is unknown or the mask is empty.
    """
    inside = np.asarray(mask) > 0
    if not inside.any():
        raise ValueError("Mask is empty")
    if mode == "dilated":
        return ndimage.binary_dilation(inside, iterations=DILATION_VOXELS).astype(np.uint8)
    if mode == "bbox":
        out = np.zeros(inside.shape, dtype=np.uint8)
        box = ndimage.find_objects(inside.astype(int))[0]
        out[box] = 1
        return out
    raise ValueError(f"Unknown mask mode '{mode}', expected 'dilated' or 'bbox'")
