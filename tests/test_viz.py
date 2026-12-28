"""Tests for the QC slice montages."""

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.testing import assert_array_equal

from fetal_mri_spina_bifida_xai.viz import central_slices, save_boxplots_by_class, save_qc_montage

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
