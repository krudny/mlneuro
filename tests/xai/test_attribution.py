"""Shares of heatmap mass per tissue and on the brain edge."""

import math

import numpy as np
import pandas as pd
import pytest

from fetal_mri_spina_bifida_xai.xai.attribution import (
    TISSUE_NAMES,
    boundary_share,
    summarize_attributions,
    tissue_shares,
)


class TestTissueShares:
    def test_mass_is_split_by_label(self) -> None:
        heatmap = np.array([1.0, 3.0, 4.0, 2.0]).reshape(1, 1, 4)
        segmentation = np.array([0, 4, 4, 5]).reshape(1, 1, 4)

        shares = tissue_shares(heatmap, segmentation)

        assert shares == pytest.approx(
            {"BG": 0.1, "CSF": 0, "GM": 0, "WM": 0, "LV": 0.7, "CBM": 0.2, "SGM": 0, "BS": 0}
        )

    def test_an_empty_heatmap_has_no_shares(self) -> None:
        shares = tissue_shares(np.zeros((2, 2, 2)), np.zeros((2, 2, 2), dtype=np.uint8))

        assert list(shares) == list(TISSUE_NAMES)
        assert all(map(math.isnan, shares.values()))


class TestBoundaryShare:
    def test_a_uniform_map_gives_the_share_of_edge_voxels(self) -> None:
        mask = np.zeros((7, 7, 7), dtype=np.uint8)
        mask[1:6, 1:6, 1:6] = 1

        share = boundary_share(np.ones(mask.shape), mask, width_voxels=1)

        # 125 voxels, of which the inner 3 x 3 x 3 are not on the edge.
        assert share == pytest.approx(98 / 125)

    def test_no_mass_inside_the_mask_is_undefined(self) -> None:
        mask = np.zeros((3, 3, 3), dtype=np.uint8)
        mask[1, 1, 1] = 1

        assert math.isnan(boundary_share(np.zeros(mask.shape), mask))


class TestSummarizeAttributions:
    def test_means_per_outcome_and_correctness(self) -> None:
        shares = pd.DataFrame(
            {"outcome": ["TP", "TN", "FP"], "LV": [0.6, 0.2, 0.1], "boundary": [0.1, 0.3, 0.5]}
        )

        summary = summarize_attributions(shares)

        pd.testing.assert_frame_equal(
            summary,
            pd.DataFrame(
                {
                    "n": [1, 1, 1, 2, 1],
                    "LV": [0.6, 0.2, 0.1, 0.4, 0.1],
                    "boundary": [0.1, 0.3, 0.5, 0.2, 0.5],
                },
                index=pd.Index(["TP", "TN", "FP", "correct", "incorrect"], name="group"),
            ),
        )
