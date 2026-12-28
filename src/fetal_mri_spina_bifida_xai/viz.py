"""Slice montages for quality control, shared with the explainability work."""

import logging
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed: figures are only written to files

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd

logger = logging.getLogger(__name__)


def central_slices(volume: npt.NDArray[np.floating]) -> list[npt.NDArray[np.floating]]:
    """Take the three central slices of a 3D volume.

    Args:
        volume: Array with axes (x, y, z).

    Returns:
        The sagittal (fixed x), coronal (fixed y) and axial (fixed z) slice through the middle,
        each rotated so that the anatomical up direction points up in an image.
    """
    centre = [size // 2 for size in volume.shape]
    planes = (volume[centre[0], :, :], volume[:, centre[1], :], volume[:, :, centre[2]])
    return [np.rot90(plane) for plane in planes]


def save_qc_montage(
    items: Sequence[tuple[str, npt.NDArray[np.floating], npt.NDArray[np.integer]]], path: Path
) -> None:
    """Write a grid image: one row per volume, three central views with the brain mask outlined.

    Args:
        items: Triples of (title, image, mask), all volumes with the same shape.
        path: PNG file to write; its folder is created if needed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(len(items), 3, figsize=(6, 2 * len(items)), squeeze=False)
    for row, (title, image, mask) in zip(axes, items, strict=True):
        for axis, plane, mask_plane in zip(
            row,
            central_slices(image),
            central_slices(mask.astype(float)),
            strict=True,
        ):
            axis.imshow(plane, cmap="gray", vmin=-2, vmax=3)
            axis.contour(mask_plane, levels=[0.5], colors="red", linewidths=0.6)
            axis.axis("off")
        row[0].set_title(title, fontsize=7, loc="left")
    figure.tight_layout()
    figure.savefig(path, dpi=100)
    plt.close(figure)
    logger.info("wrote %s", path)


def save_boxplots_by_class(
    table: pd.DataFrame, columns: Sequence[str], class_column: str, path: Path
) -> None:
    """Write one box plot (with the points) per column, split by class.

    Args:
        table: Table with the ``columns`` and ``class_column``.
        columns: Numeric columns to plot, one panel each.
        class_column: Column that defines the groups, for example ``label_name``.
        path: PNG file to write; its folder is created if needed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    groups = sorted(set(table[class_column]))
    figure, axes = plt.subplots(1, len(columns), figsize=(3.2 * len(columns), 3.5), squeeze=False)
    for axis, column in zip(axes[0], columns, strict=True):
        data = [table.loc[table[class_column] == g, column].dropna().tolist() for g in groups]
        axis.boxplot(data, tick_labels=groups, showfliers=False)
        for position, values in enumerate(data, start=1):
            jitter = np.linspace(-0.12, 0.12, max(len(values), 1))[: len(values)]
            axis.scatter(position + jitter, values, s=8, alpha=0.6, color="black")
        axis.set_title(column, fontsize=9)
        axis.tick_params(axis="x", labelsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=100)
    plt.close(figure)
    logger.info("wrote %s", path)
