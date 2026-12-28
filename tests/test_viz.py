"""Tests for the slice montages and the figure helpers."""

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.testing import assert_array_equal

from fetal_mri_spina_bifida_xai.viz import (
    central_slices,
    save_auc_barplot,
    save_boxplots_by_class,
    save_confounder_overview,
    save_qc_montage,
    save_scatter_vs_age,
)

from .conftest import make_labels_table

# The first eight bytes of every PNG file.
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class TestCentralSlices:
    # ------------------ slices ----------------

    def test_the_three_planes_are_taken_through_the_middle_and_rotated_upright(self) -> None:
        volume = np.arange(4 * 6 * 8, dtype=float).reshape(4, 6, 8)

        sagittal, coronal, axial = central_slices(volume)

        # Centre indices are 2, 3 and 4; np.rot90 turns the last axis into the vertical one.
        assert_array_equal(sagittal, np.rot90(volume[2, :, :]))
        assert_array_equal(coronal, np.rot90(volume[:, 3, :]))
        assert_array_equal(axial, np.rot90(volume[:, :, 4]))
        assert (sagittal.shape, coronal.shape, axial.shape) == ((8, 6), (8, 4), (6, 4))


class TestSaveQcMontage:
    # ------------------ file ----------------

    def test_a_png_is_written_and_missing_folders_are_created(self, tmp_path: Path) -> None:
        image = np.random.default_rng(0).normal(size=(8, 8, 8))
        mask = np.zeros((8, 8, 8), dtype=np.uint8)
        mask[2:6, 2:6, 2:6] = 1
        path = tmp_path / "reports" / "qc" / "montage.png"

        save_qc_montage([("sub-001", image, mask), ("sub-002", image, mask)], path)

        assert path.read_bytes()[:8] == PNG_SIGNATURE


class TestSaveBoxplotsByClass:
    # ------------------ file ----------------

    def test_a_png_with_one_panel_per_column_is_written(self, tmp_path: Path) -> None:
        table = pd.DataFrame(
            {
                "label_name": ["neurotypical"] * 3 + ["spina_bifida"] * 3,
                "volume": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                "ratio": [0.1, 0.2, 0.3, 0.4, np.nan, 0.6],
            }
        )
        path = tmp_path / "out" / "boxplots.png"

        save_boxplots_by_class(table, ["volume", "ratio"], "label_name", path)

        assert path.read_bytes()[:8] == PNG_SIGNATURE


def _table() -> pd.DataFrame:
    return make_labels_table(
        {(0, "mial"): 4, (0, "irtk"): 3, (1, "mial"): 5, (1, "irtk"): 2}
    ).assign(vol=lambda t: t["gestational_age_weeks"] * 100.0)


class TestSaveConfounderOverview:
    # ------------------ file ----------------

    def test_a_png_is_written_and_missing_folders_are_created(self, tmp_path: Path) -> None:
        path = tmp_path / "figures" / "confounders.png"

        save_confounder_overview(_table(), path)

        assert path.read_bytes()[:8] == PNG_SIGNATURE


class TestSaveScatterVsAge:
    # ------------------ file ----------------

    def test_a_png_is_written_with_a_logarithmic_panel(self, tmp_path: Path) -> None:
        path = tmp_path / "scatter.png"

        save_scatter_vs_age(_table(), ["vol", "srr_quality"], path, log_columns=["vol"])

        assert path.read_bytes()[:8] == PNG_SIGNATURE


class TestSaveAucBarplot:
    # ------------------ file ----------------

    def test_a_png_is_written(self, tmp_path: Path) -> None:
        auc = pd.DataFrame(
            {"mean AUC": [0.7, 0.9], "std over folds": [0.1, 0.05]},
            index=pd.Index(["age", "volume"], name="predictors"),
        )
        path = tmp_path / "auc.png"

        save_auc_barplot(auc, path)

        assert path.read_bytes()[:8] == PNG_SIGNATURE
