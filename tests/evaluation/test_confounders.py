"""Stratified AUC, sensitivity checks and the ablation masks."""

import math
import re

import numpy as np
import pandas as pd
import pytest

from fetal_mri_spina_bifida_xai.evaluation.confounders import (
    dilate_or_bbox_mask,
    sensitivity_checks,
    stratified_auc,
)

# mial is perfectly ranked, irtk is inverted; sub-006 has an age conflict, sub-001 a tilted grid.
PREDICTIONS = pd.DataFrame(
    {
        "subject_id": [f"sub-{i:03d}" for i in range(1, 7)],
        "label": [1, 0, 1, 0, 1, 0],
        "prob": [0.9, 0.1, 0.2, 0.8, 0.7, 0.3],
        "recon_method": ["mial", "mial", "irtk", "irtk", "mial", "mial"],
        "gestational_age_weeks": [22.0, 23.0, 24.0, 30.0, 31.0, 32.0],
        "surgery_status": ["pre", "none", "post", "none", "post", "none"],
        "qc_flag": ["oblique_affine", "", "", "", "", ""],
        "ga_conflict": [False, False, False, False, False, True],
    }
)


class TestStratifiedAuc:
    @pytest.mark.parametrize(
        ("column", "expected"),
        [
            pytest.param("recon_method", [("irtk", 2, 1, 0.0), ("mial", 4, 2, 1.0)], id="method"),
            # Median 27: young holds 1, 2, 3 (one of two pairs ordered), old 4, 5, 6.
            pytest.param(
                "gestational_age_weeks", [("old", 3, 1, 0.5), ("young", 3, 2, 1.0)], id="age"
            ),
            # Each status against the three neurotypical subjects (0.1, 0.8, 0.3).
            pytest.param("surgery_status", [("post", 5, 2, 0.5), ("pre", 4, 1, 1.0)], id="surgery"),
        ],
    )
    def test_auc_per_group(self, column: str, expected: list[tuple[str, int, int, float]]) -> None:
        result = stratified_auc(PREDICTIONS, column)

        assert list(result.itertuples(index=False, name=None)) == [
            (group, n, positive, pytest.approx(auc)) for group, n, positive, auc in expected
        ]

    def test_a_group_with_one_class_has_no_auc(self) -> None:
        result = stratified_auc(PREDICTIONS.assign(recon_method=["a", "b"] * 3), "recon_method")

        assert [math.isnan(v) for v in result["roc_auc"]] == [True, True]


class TestSensitivityChecks:
    def test_each_check_drops_its_subjects(self) -> None:
        result = sensitivity_checks(PREDICTIONS)

        assert result[["check", "n", "tp", "tn"]].values.tolist() == [
            ["all", 6, 2, 2],
            ["no_oblique", 5, 1, 2],
            ["no_ga_conflict", 5, 2, 1],
        ]


class TestDilateOrBboxMask:
    def test_bbox_fills_the_box_around_the_mask(self) -> None:
        mask = np.zeros((6, 6, 6), dtype=np.uint8)
        mask[1, 1, 1] = mask[3, 4, 2] = 1

        result = dilate_or_bbox_mask(mask, "bbox")

        expected = np.zeros_like(mask)
        expected[1:4, 1:5, 1:3] = 1
        np.testing.assert_array_equal(result, expected)

    def test_dilation_grows_a_voxel_by_five(self) -> None:
        mask = np.zeros((13, 13, 13), dtype=np.uint8)
        mask[6, 6, 6] = 1

        result = dilate_or_bbox_mask(mask, "dilated")

        # The lattice points with |x| + |y| + |z| <= 5.
        assert (int(result.sum()), result.dtype) == (231, np.uint8)

    def test_an_empty_mask_is_rejected(self) -> None:
        with pytest.raises(ValueError, match=re.escape("Mask is empty")):
            dilate_or_bbox_mask(np.zeros((3, 3, 3), dtype=np.uint8), "bbox")

    def test_an_unknown_mode_is_rejected(self) -> None:
        with pytest.raises(ValueError, match=re.escape("Unknown mask mode 'round'")):
            dilate_or_bbox_mask(np.ones((3, 3, 3), dtype=np.uint8), "round")  # pyright: ignore
