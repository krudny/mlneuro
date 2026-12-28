"""Tests for tissue volumes computed from segmentations."""

import math
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from fetal_mri_spina_bifida_xai.config import PROJECT_ROOT
from fetal_mri_spina_bifida_xai.data.features import (
    FEATURE_COLUMNS,
    TISSUES,
    compute_features,
    tissue_volumes,
)
from fetal_mri_spina_bifida_xai.data.labels import build_labels
from fetal_mri_spina_bifida_xai.data.metadata import read_participants

from ..conftest import DATASET_NAME, write_scan

# Repository root, where the real archive would be (data/raw is git-ignored).
REAL_DSEG = PROJECT_ROOT / "data/raw/feta_2.4/dseg.tsv"


def _segmentation() -> np.ndarray:
    """A 10 x 10 x 10 segmentation: 12 voxels of WM (3), 8 of ventricle (4), 4 of cerebellum (5)."""
    seg = np.zeros((10, 10, 10), dtype=np.float32)
    seg[0:3, 0:2, 0:2] = 3
    seg[5:7, 5:7, 5:7] = 4
    seg[8:10, 8:10, 8:9] = 5
    return seg


class TestTissueVolumes:
    # ------------------ values ----------------

    def test_volumes_fractions_and_the_ventricle_cerebellum_ratio_follow_the_voxel_counts(
        self,
    ) -> None:
        volumes = tissue_volumes(_segmentation(), voxel_mm3=8.0)

        # 12 + 8 + 4 = 24 labelled voxels of 8 mm^3 each: 96, 64 and 32 mm^3 of 192 mm^3 in total.
        assert volumes == {
            "vol_mm3_csf": 0.0,
            "vol_mm3_gm": 0.0,
            "vol_mm3_wm": 96.0,
            "vol_mm3_lv": 64.0,
            "vol_mm3_cbm": 32.0,
            "vol_mm3_sgm": 0.0,
            "vol_mm3_bs": 0.0,
            "total_mm3": 192.0,
            "frac_csf": 0.0,
            "frac_gm": 0.0,
            "frac_wm": 0.5,
            "frac_lv": pytest.approx(1 / 3),
            "frac_cbm": pytest.approx(1 / 6),
            "frac_sgm": 0.0,
            "frac_bs": 0.0,
            "ratio_lv_cbm": 2.0,
        }

    def test_the_fractions_of_the_seven_tissues_sum_to_one(self) -> None:
        # Tissue v gets v voxels (1 + 2 + ... + 7 = 28), laid out along one axis.
        seg = np.repeat(np.arange(1, 8), np.arange(1, 8)).reshape(28, 1, 1)

        volumes = tissue_volumes(seg, voxel_mm3=0.125)

        assert sum(volumes[f"frac_{name}"] for name in TISSUES.values()) == pytest.approx(1.0)

    def test_the_background_is_not_part_of_the_total(self) -> None:
        volumes = tissue_volumes(_segmentation(), voxel_mm3=1.0)

        assert volumes["total_mm3"] == 24.0

    def test_an_empty_cerebellum_gives_a_nan_ratio(self) -> None:
        seg = np.zeros((4, 4, 4))
        seg[0, 0, 0] = 4
        seg[1, 1, 1] = 3

        assert math.isnan(tissue_volumes(seg, voxel_mm3=1.0)["ratio_lv_cbm"])

    # ------------------ errors ----------------

    def test_a_value_outside_0_to_7_is_rejected(self) -> None:
        seg = _segmentation()
        seg[9, 9, 9] = 13  # an erroneous label number, as FeTA 2.1 removed from some files

        with pytest.raises(ValueError, match=re.escape("unexpected label values: [13]")):
            tissue_volumes(seg, voxel_mm3=1.0)

    def test_a_segmentation_without_labels_is_rejected(self) -> None:
        with pytest.raises(ValueError, match=re.escape("Segmentation has no labelled voxel")):
            tissue_volumes(np.zeros((3, 3, 3)), voxel_mm3=1.0)


class TestComputeFeatures:
    # ------------------ table ----------------

    def test_every_subject_gets_the_volume_of_its_blob_in_cubic_millimetres(
        self, archive: tuple[Path, Path]
    ) -> None:
        raw_dir, extended = archive
        labels = build_labels(
            read_participants(extended), raw_dir / DATASET_NAME, raw_dir, None
        ).table

        features = compute_features(labels, raw_dir)

        # Each synthetic blob is 8 x 6 x 4 = 192 voxels of WM at 2 mm (8 mm^3 per voxel), also
        # for the tilted grid, whose affine determinant is the same.
        assert list(features.columns) == FEATURE_COLUMNS
        assert features["subject_id"].tolist() == labels["subject_id"].tolist()
        assert_allclose(features["vol_mm3_wm"], 1536.0)
        assert_allclose(features["total_mm3"], 1536.0)
        assert_allclose(features["frac_wm"], 1.0)
        assert features["ratio_lv_cbm"].isna().tolist() == [True] * len(features)

    def test_the_voxel_volume_comes_from_each_segmentations_own_header(
        self, tmp_path: Path
    ) -> None:
        raw_dir = tmp_path
        write_scan(raw_dir, "fine", spacing=(1.0, 1.0, 1.0))
        write_scan(raw_dir, "coarse", spacing=(2.0, 2.0, 2.0))
        labels = pd.DataFrame(
            {
                "subject_id": ["fine", "coarse"],
                "seg_path": ["fine_dseg.nii.gz", "coarse_dseg.nii.gz"],
            }
        )

        features = compute_features(labels, raw_dir)

        # 192 voxels of 1 mm^3 and of 8 mm^3.
        assert features["vol_mm3_wm"].tolist() == pytest.approx([192.0, 1536.0])

    def test_a_tilted_grid_has_the_same_voxel_volume_as_an_aligned_one(
        self, tmp_path: Path
    ) -> None:
        write_scan(tmp_path, "tilted", tilt_deg=25.0)
        labels = pd.DataFrame({"subject_id": ["tilted"], "seg_path": ["tilted_dseg.nii.gz"]})

        assert compute_features(labels, tmp_path)["vol_mm3_wm"].tolist() == pytest.approx([1536.0])

    # ------------------ errors ----------------

    def test_a_missing_segmentation_is_reported_by_path(self, tmp_path: Path) -> None:
        labels = pd.DataFrame({"subject_id": ["sub-001"], "seg_path": ["nope_dseg.nii.gz"]})

        with pytest.raises(
            FileNotFoundError,
            match=re.escape(f"Image file not found: {tmp_path / 'nope_dseg.nii.gz'}"),
        ):
            compute_features(labels, tmp_path)

    def test_a_bad_segmentation_is_reported_with_its_subject(self, tmp_path: Path) -> None:
        affine = np.diag([1.0, 1.0, 1.0, 1.0])
        nib.save(
            nib.Nifti1Image(np.zeros((3, 3, 3), dtype=np.uint8), affine), tmp_path / "e.nii.gz"
        )
        labels = pd.DataFrame({"subject_id": ["sub-009"], "seg_path": ["e.nii.gz"]})

        with pytest.raises(
            ValueError, match=re.escape("sub-009: Segmentation has no labelled voxel")
        ):
            compute_features(labels, tmp_path)


@pytest.mark.real_data
@pytest.mark.skipif(not REAL_DSEG.is_file(), reason="needs the FeTA archive in data/raw")
def test_the_tissue_numbers_match_the_archives_dseg_table() -> None:
    table = pd.read_csv(REAL_DSEG, sep="\t")

    # dseg.tsv lists "index, name, abbreviation"; our short names are its lower-cased abbreviations.
    assert dict(zip(table["index"], table["abbreviation"].str.lower(), strict=True)) == {
        0: "bg",
        1: "csf",
        2: "gm",
        3: "wm",
        4: "lv",
        5: "cbm",
        6: "sgm",
        7: "bs",
    }
    assert TISSUES == {1: "csf", 2: "gm", 3: "wm", 4: "lv", 5: "cbm", 6: "sgm", 7: "bs"}
