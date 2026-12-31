"""Where the heatmap mass lies, measured against the segmentation."""

import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import ndimage

# Index = value in dseg.tsv.
TISSUE_NAMES = ("BG", "CSF", "GM", "WM", "LV", "CBM", "SGM", "BS")
SHARE_COLUMNS = [*TISSUE_NAMES, "boundary"]


def tissue_shares(
    heatmap: npt.NDArray[np.floating],
    segmentation: npt.NDArray[np.integer],
    tissue_names: Sequence[str] = TISSUE_NAMES,
) -> dict[str, float]:
    """Share of the heatmap mass on each tissue label.

    A large tissue gets a large share even from a uniform heatmap; compare with its volume.

    Args:
        heatmap: Non-negative 3D map.
        segmentation: Labels of the same shape.
        tissue_names: Name of label 0, 1, ...

    Returns:
        Name -> share; all NaN for an empty heatmap.
    """
    total = float(heatmap.sum())
    return {
        name: float(heatmap[segmentation == value].sum()) / total if total else math.nan
        for value, name in enumerate(tissue_names)
    }


def boundary_share(
    heatmap: npt.NDArray[np.floating],
    brain_mask: npt.NDArray[np.integer],
    width_voxels: int = 2,
) -> float:
    """Share of the in-brain heatmap mass that lies on the edge of the brain mask.

    Args:
        heatmap: Non-negative 3D map.
        brain_mask: Mask of the same shape.
        width_voxels: Thickness of the edge.

    Returns:
        Edge mass over mass inside the mask; NaN if there is none inside.
    """
    inside = brain_mask > 0
    interior = np.asarray(ndimage.binary_erosion(inside, iterations=width_voxels), dtype=bool)
    edge = inside & ~interior
    total = float(heatmap[inside].sum())
    return float(heatmap[edge].sum()) / total if total else math.nan


def summarize_attributions(shares_df: pd.DataFrame) -> pd.DataFrame:
    """Mean shares per outcome and for correct against incorrect predictions.

    Args:
        shares_df: ``outcome`` (TP, TN, FP, FN) and share columns.

    Returns:
        One row per group present, with ``n`` and the mean of every share column.
    """
    columns = [c for c in SHARE_COLUMNS if c in shares_df.columns]
    outcome = shares_df["outcome"]
    groups = {name: outcome == name for name in ("TP", "TN", "FP", "FN")}
    groups["correct"] = outcome.isin(["TP", "TN"])
    groups["incorrect"] = outcome.isin(["FP", "FN"])
    rows = {
        name: {"n": len(part), **part[columns].mean().to_dict()}
        for name, part in ((n, shares_df.loc[chosen]) for n, chosen in groups.items())
        if len(part)
    }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("group")
