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


def save_confounder_overview(table: pd.DataFrame, path: Path) -> None:
    """Write three panels: gestational age and SRR quality by class, and recon method by class.

    Args:
        table: Labels table with ``label_name``, ``gestational_age_weeks``, ``srr_quality`` and
            ``recon_method``.
        path: PNG file to write; its folder is created if needed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for name in sorted(set(table["label_name"])):
        group = table[table["label_name"] == name]
        axes[0].hist(
            group["gestational_age_weeks"], bins=np.arange(20, 36, 1.0), alpha=0.6, label=name
        )
        axes[1].hist(group["srr_quality"], bins=np.arange(0.75, 3.5, 0.5), alpha=0.6, label=name)
    axes[0].set(title="Gestational age (weeks)", xlabel="weeks", ylabel="subjects")
    axes[1].set(title="SRR quality rating", xlabel="rating")
    axes[0].legend()
    pd.crosstab(table["recon_method"], table["label_name"]).plot.bar(
        ax=axes[2], rot=0, title="Reconstruction method"
    )
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)
    logger.info("wrote %s", path)


def save_scatter_vs_age(
    table: pd.DataFrame, columns: Sequence[str], path: Path, log_columns: Sequence[str] = ()
) -> None:
    """Write one scatter panel per column against gestational age, coloured by class.

    Args:
        table: Table with ``label_name``, ``gestational_age_weeks`` and the ``columns``.
        columns: Columns to plot on the vertical axis, one panel each.
        path: PNG file to write; its folder is created if needed.
        log_columns: The columns to draw on a logarithmic axis.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, len(columns), figsize=(4.3 * len(columns), 3.8), squeeze=False)
    for axis, column in zip(axes[0], columns, strict=True):
        for name in sorted(set(table["label_name"])):
            group = table[table["label_name"] == name]
            axis.scatter(group["gestational_age_weeks"], group[column], label=name, s=18)
        axis.set(xlabel="gestational age (weeks)", title=column)
        if column in log_columns:
            axis.set_yscale("log")
    axes[0][0].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)
    logger.info("wrote %s", path)


def save_auc_barplot(auc: pd.DataFrame, path: Path) -> None:
    """Write horizontal bars of mean AUC with the standard deviation over folds as error bars.

    Args:
        auc: Output of :func:`fetal_mri_spina_bifida_xai.evaluation.baselines.auc_table`.
        path: PNG file to write; its folder is created if needed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7, 3))
    axis.barh(auc.index, auc["mean AUC"], xerr=auc["std over folds"], color="#4c72b0")
    axis.axvline(0.5, color="grey", ls="--")
    axis.set(xlim=(0.3, 1.05), xlabel="ROC-AUC (mean +- std over folds)", title="Baselines")
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)
    logger.info("wrote %s", path)
