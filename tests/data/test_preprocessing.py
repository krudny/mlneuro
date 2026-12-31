"""Tests for the preprocessing pipeline on synthetic NIfTI volumes."""

import hashlib
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from fetal_mri_spina_bifida_xai.config import PreprocessingConfig
from fetal_mri_spina_bifida_xai.data.preprocessing import (
    brain_bbox,
    crop_or_pad,
    load_volume,
    normalise,
    preprocess_segmentation,
    preprocess_volume,
    reorient_ras,
    resample,
)

from ..conftest import (
    BACKGROUND,
    BLOB_SLICES,
    SYNTHETIC_PREPROCESSING,
    SYNTHETIC_SHAPE,
    truncate_file,
    write_scan,
)


class TestLoadVolume:
    # ------------------ errors ----------------

    def test_a_missing_file_is_reported_by_its_path(self, tmp_path: Path) -> None:
        missing = tmp_path / "sub-404_T2w.nii.gz"

        with pytest.raises(FileNotFoundError, match=re.escape(f"Image file not found: {missing}")):
            load_volume(missing)

    def test_a_truncated_file_is_reported_by_path_with_the_original_error_as_cause(
        self, tmp_path: Path
    ) -> None:
        scan = write_scan(tmp_path, "sub-001")
        truncate_file(scan.image)

        with pytest.raises(
            ValueError, match=re.escape(f"Cannot read {scan.image} as a NIfTI image")
        ) as raised:
            load_volume(scan.image)

        assert isinstance(raised.value.__cause__, (OSError, EOFError))

    def test_a_file_that_is_not_gzip_nor_nifti_at_all_is_reported_by_path(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "garbage.nii.gz"
        path.write_bytes(b"this is not an image")

        with pytest.raises(ValueError, match=re.escape(f"Cannot read {path} as a NIfTI image")):
            load_volume(path)

    def test_a_file_that_is_not_a_nifti_image_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "scan.mgz"
        nib.save(
            nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4)), path
        )  # saved as MGH

        with pytest.raises(ValueError, match=re.escape(f"{path} is not a NIfTI image")):
            load_volume(path)


class TestReorientRas:
    # ------------------ orientation ----------------

    def test_an_x_flipped_scan_gets_the_same_array_as_the_ras_one(self, tmp_path: Path) -> None:
        ras = write_scan(tmp_path, "ras")
        las = write_scan(tmp_path, "las", flip_x=True)

        reoriented = reorient_ras(load_volume(las.image))

        assert nib.aff2axcodes(reoriented.affine) == ("R", "A", "S")
        assert_array_equal(
            np.asanyarray(reoriented.dataobj), np.asanyarray(load_volume(ras.image).dataobj)
        )


class TestBrainBbox:
    # ------------------ box ----------------

    def test_the_margin_is_added_in_voxels_on_every_side(self) -> None:
        mask = np.zeros((20, 20, 20))
        mask[8:12, 9:13, 10:14] = 1

        # 4 mm at 2 mm per voxel is 2 voxels.
        box = brain_bbox(mask, (2.0, 2.0, 2.0), margin_mm=4.0)

        assert box == (slice(6, 14), slice(7, 15), slice(8, 16))

    def test_the_margin_is_rounded_up_to_whole_voxels_per_axis(self) -> None:
        mask = np.zeros((20, 20, 20))
        mask[10, 10, 10] = 1

        # 3 mm is 1.5 voxels at 2 mm (-> 2) and 0.75 voxels at 4 mm (-> 1).
        box = brain_bbox(mask, (2.0, 4.0, 4.0), margin_mm=3.0)

        assert box == (slice(8, 13), slice(9, 12), slice(9, 12))

    def test_the_box_stops_at_the_edge_of_the_array(self) -> None:
        mask = np.zeros((10, 10, 10))
        mask[0:2, 8:10, 4:6] = 1

        box = brain_bbox(mask, (1.0, 1.0, 1.0), margin_mm=3.0)

        assert box == (slice(0, 5), slice(5, 10), slice(1, 9))

    def test_any_positive_label_counts_as_brain(self) -> None:
        mask = np.zeros((10, 10, 10), dtype=np.uint8)
        mask[5, 5, 5] = 7

        assert brain_bbox(mask, (1.0, 1.0, 1.0), margin_mm=0.0) == (
            slice(5, 6),
            slice(5, 6),
            slice(5, 6),
        )

    # ------------------ errors ----------------

    def test_an_empty_mask_is_rejected(self) -> None:
        with pytest.raises(
            ValueError, match=re.escape("Segmentation has no foreground voxel, cannot locate")
        ):
            brain_bbox(np.zeros((4, 4, 4)), (1.0, 1.0, 1.0), margin_mm=1.0)


class TestResample:
    # ------------------ shape ----------------

    def test_a_2_mm_voxel_resampled_to_1_mm_doubles_each_side(self) -> None:
        volume = np.ones((5, 6, 7))

        out = resample(volume, (2.0, 2.0, 2.0), (1.0, 1.0, 1.0), order=1)

        assert out.shape == (10, 12, 14)
        assert out.dtype == np.float32

    def test_each_axis_is_scaled_by_its_own_spacing_ratio(self) -> None:
        volume = np.ones((4, 4, 4))

        out = resample(volume, (1.0, 2.0, 4.0), (2.0, 2.0, 1.0), order=1)

        assert out.shape == (2, 4, 16)

    def test_downsampling_halves_each_side(self) -> None:
        out = resample(np.ones((10, 10, 10)), (1.0, 1.0, 1.0), (2.0, 2.0, 2.0), order=1)

        assert out.shape == (5, 5, 5)

    # ------------------ values ----------------

    def test_a_block_mask_keeps_its_physical_extent_with_nearest_neighbour(self) -> None:
        volume = np.zeros((8, 8, 8))
        volume[2:4, 2:6, 4:6] = 1

        out = resample(volume, (2.0, 2.0, 2.0), (1.0, 1.0, 1.0), order=0)

        expected = np.zeros((16, 16, 16), dtype=np.float32)
        expected[4:8, 4:12, 8:12] = 1
        assert_array_equal(out, expected)

    def test_linear_interpolation_keeps_a_constant_volume_constant_up_to_the_border(self) -> None:
        out = resample(np.full((6, 6, 6), 5.0), (2.0, 2.0, 2.0), (1.0, 1.0, 1.0), order=1)

        assert_allclose(out, 5.0)


class TestCropOrPad:
    # ------------------ shape ----------------

    def test_a_smaller_volume_is_zero_padded_around_its_centre(self) -> None:
        out = crop_or_pad(np.ones((2, 2, 2)), (4, 4, 4))

        expected = np.zeros((4, 4, 4), dtype=np.float32)
        expected[1:3, 1:3, 1:3] = 1
        assert_array_equal(out, expected)

    def test_a_larger_volume_is_cropped_around_its_centre(self) -> None:
        volume = np.arange(6 * 4 * 4, dtype=np.float32).reshape(6, 4, 4)

        out = crop_or_pad(volume, (2, 4, 4))

        assert_array_equal(out, volume[2:4])

    def test_an_odd_padding_puts_the_extra_voxel_at_the_end(self) -> None:
        out = crop_or_pad(np.ones((3, 1, 1)), (6, 1, 1))

        assert out[:, 0, 0].tolist() == [0.0, 1.0, 1.0, 1.0, 0.0, 0.0]

    def test_an_axis_can_be_cropped_while_another_is_padded(self) -> None:
        out = crop_or_pad(np.ones((6, 2, 3)), (4, 4, 3))

        assert out.shape == (4, 4, 3)
        assert out.dtype == np.float32


class TestNormalise:
    # ------------------ statistics ----------------

    def test_inside_the_mask_the_mean_is_0_and_the_std_is_1_and_outside_it_stays_0(self) -> None:
        rng = np.random.default_rng(1)
        image = np.full((10, 10, 10), 50.0)
        mask = np.zeros((10, 10, 10), dtype=np.uint8)
        mask[2:8, 2:8, 2:8] = 1
        image[mask > 0] = rng.normal(200.0, 30.0, size=216)

        out = normalise(image, mask, (0.5, 99.5))

        assert out.dtype == np.float32
        assert out[mask > 0].mean() == pytest.approx(0.0, abs=1e-5)
        assert out[mask > 0].std() == pytest.approx(1.0, abs=1e-5)
        assert_array_equal(out[mask == 0], np.zeros(784, dtype=np.float32))

    def test_the_background_level_does_not_change_the_result(self) -> None:
        mask = np.zeros((6, 6, 6), dtype=np.uint8)
        mask[1:5, 1:5, 1:5] = 1
        brain = np.random.default_rng(2).normal(100.0, 10.0, size=(6, 6, 6))
        dark = np.where(mask > 0, brain, 0.0)
        bright = np.where(mask > 0, brain, 900.0)

        assert_array_equal(normalise(dark, mask, (1, 99)), normalise(bright, mask, (1, 99)))

    def test_values_above_the_upper_percentile_are_clipped_to_it(self) -> None:
        # Ten masked voxels with intensities 1..10; the 80th percentile of 1..10 is 8.2, so both
        # 9 and 10 clip to 8.2 while 8 is untouched.
        image = np.zeros((10, 1, 1))
        image[:, 0, 0] = np.arange(1, 11)
        mask = np.ones((10, 1, 1))

        out = normalise(image, mask, (0.0, 80.0))

        assert out[9, 0, 0] == out[8, 0, 0]
        assert out[8, 0, 0] > out[7, 0, 0]

    # ------------------ errors ----------------

    def test_shapes_that_differ_are_rejected(self) -> None:
        with pytest.raises(
            ValueError, match=re.escape("Image shape (2, 2, 2) differs from mask shape (3, 3, 3)")
        ):
            normalise(np.ones((2, 2, 2)), np.ones((3, 3, 3)), (1, 99))

    def test_an_empty_mask_is_rejected(self) -> None:
        with pytest.raises(ValueError, match=re.escape("Mask is empty, nothing to normalise")):
            normalise(np.ones((2, 2, 2)), np.zeros((2, 2, 2)), (1, 99))

    def test_constant_intensities_inside_the_mask_are_rejected(self) -> None:
        with pytest.raises(ValueError, match=re.escape("Intensities inside the mask are constant")):
            normalise(np.full((2, 2, 2), 4.0), np.ones((2, 2, 2)), (1, 99))


class TestPreprocessVolume:
    # ------------------ output ----------------

    def test_the_mask_is_the_blob_centred_in_the_target_shape(self, tmp_path: Path) -> None:
        scan = write_scan(tmp_path, "sub-001")

        _, mask = preprocess_volume(scan.image, scan.seg, SYNTHETIC_PREPROCESSING)

        # Blob 8 x 6 x 4 voxels at [8:16, 7:13, 6:10]. Box with a 2 voxel margin: [6:18, 5:15, 4:12]
        # (12 x 10 x 8), padded to 16 with 2, 3 and 4 voxels before: the blob lands at
        # [4:12, 5:11, 6:10].
        expected = np.zeros((16, 16, 16), dtype=np.uint8)
        expected[4:12, 5:11, 6:10] = 1
        assert mask.dtype == np.uint8
        assert_array_equal(mask, expected)

    def test_the_image_has_zero_mean_and_unit_std_inside_the_mask_and_is_0_outside(
        self, tmp_path: Path
    ) -> None:
        scan = write_scan(tmp_path, "sub-001")

        image, mask = preprocess_volume(scan.image, scan.seg, SYNTHETIC_PREPROCESSING)

        assert image.shape == (16, 16, 16)
        assert image.dtype == np.float32
        assert image[mask > 0].mean() == pytest.approx(0.0, abs=1e-4)
        assert image[mask > 0].std() == pytest.approx(1.0, abs=1e-4)
        assert not image[mask == 0].any()

    def test_the_output_has_the_configured_shape_whatever_the_input_size(
        self, tmp_path: Path
    ) -> None:
        scan = write_scan(tmp_path, "big", shape=(40, 30, 28), blob=BLOB_SLICES)
        config = PreprocessingConfig(
            target_spacing_mm=(2.0, 2.0, 2.0),
            target_shape=(20, 24, 18),
            bbox_margin_mm=4.0,
            clip_percentiles=(0.5, 99.5),
        )

        image, mask = preprocess_volume(scan.image, scan.seg, config)

        assert image.shape == (20, 24, 18)
        assert mask.shape == (20, 24, 18)

    def test_resampling_to_a_finer_grid_scales_the_blob(self, tmp_path: Path) -> None:
        scan = write_scan(tmp_path, "sub-001")
        config = PreprocessingConfig(
            target_spacing_mm=(1.0, 1.0, 1.0),
            target_shape=(32, 32, 32),
            bbox_margin_mm=0.0,
            clip_percentiles=(0.5, 99.5),
        )

        _, mask = preprocess_volume(scan.image, scan.seg, config)

        # 8 x 6 x 4 voxels of 2 mm are 16 x 12 x 8 voxels of 1 mm.
        assert int(mask.sum()) == 16 * 12 * 8

    def test_a_scan_stored_in_another_orientation_gives_the_same_result(
        self, tmp_path: Path
    ) -> None:
        ras = write_scan(tmp_path, "ras")
        las = write_scan(tmp_path, "las", flip_x=True)

        ras_image, ras_mask = preprocess_volume(ras.image, ras.seg, SYNTHETIC_PREPROCESSING)
        las_image, las_mask = preprocess_volume(las.image, las.seg, SYNTHETIC_PREPROCESSING)

        assert_array_equal(las_image, ras_image)
        assert_array_equal(las_mask, ras_mask)

    def test_scans_with_different_orientation_and_voxel_size_end_up_on_the_same_grid(
        self, tmp_path: Path
    ) -> None:
        # The same physical brain, once as RAS at 2 mm (like a mial reconstruction) and once as
        # LAS at 1 mm (like an irtk one): every blob index range doubles at the finer grid.
        coarse = write_scan(tmp_path, "coarse")
        fine = write_scan(
            tmp_path,
            "fine",
            spacing=(1.0, 1.0, 1.0),
            shape=(48, 40, 32),
            blob=(slice(16, 32), slice(14, 26), slice(12, 20)),
            flip_x=True,
        )

        coarse_image, coarse_mask = preprocess_volume(
            coarse.image, coarse.seg, SYNTHETIC_PREPROCESSING
        )
        fine_image, fine_mask = preprocess_volume(fine.image, fine.seg, SYNTHETIC_PREPROCESSING)

        assert fine_image.shape == coarse_image.shape == (16, 16, 16)
        assert_array_equal(fine_mask, coarse_mask)

    # ------------------ errors ----------------

    def test_a_missing_image_is_reported_by_name(self, tmp_path: Path) -> None:
        scan = write_scan(tmp_path, "sub-001")
        missing = tmp_path / "sub-002_T2w.nii.gz"

        with pytest.raises(FileNotFoundError, match=re.escape(str(missing))):
            preprocess_volume(missing, scan.seg, SYNTHETIC_PREPROCESSING)

    def test_a_missing_segmentation_is_reported_by_name(self, tmp_path: Path) -> None:
        scan = write_scan(tmp_path, "sub-001")
        missing = tmp_path / "sub-002_dseg.nii.gz"

        with pytest.raises(FileNotFoundError, match=re.escape(str(missing))):
            preprocess_volume(scan.image, missing, SYNTHETIC_PREPROCESSING)

    def test_an_image_and_segmentation_of_different_shapes_are_rejected_naming_both(
        self, tmp_path: Path
    ) -> None:
        a = write_scan(tmp_path, "a")
        b = write_scan(tmp_path, "b", shape=(30, 20, 16))

        with pytest.raises(ValueError, match=re.escape(f"Image {a.image} has shape (24, 20, 16)")):
            preprocess_volume(a.image, b.seg, SYNTHETIC_PREPROCESSING)

    def test_an_empty_segmentation_is_rejected(self, tmp_path: Path) -> None:
        scan = write_scan(tmp_path, "sub-001")
        empty = nib.Nifti1Image(np.zeros(SYNTHETIC_SHAPE, dtype=np.uint8), np.diag([2, 2, 2, 1.0]))
        nib.save(empty, scan.seg)

        with pytest.raises(ValueError, match=re.escape("Segmentation has no foreground voxel")):
            preprocess_volume(scan.image, scan.seg, SYNTHETIC_PREPROCESSING)

    def test_a_brain_larger_than_the_target_shape_is_rejected_instead_of_cut(
        self, tmp_path: Path
    ) -> None:
        scan = write_scan(tmp_path, "sub-001")
        too_small = PreprocessingConfig(
            target_spacing_mm=(2.0, 2.0, 2.0),
            target_shape=(6, 16, 16),
            bbox_margin_mm=4.0,
            clip_percentiles=(0.5, 99.5),
        )

        with pytest.raises(ValueError, match=re.escape("does not fit in target shape (6, 16, 16)")):
            preprocess_volume(scan.image, scan.seg, too_small)

    def test_the_background_of_the_raw_scan_never_reaches_the_output(self, tmp_path: Path) -> None:
        scan = write_scan(tmp_path, "sub-001")

        image, mask = preprocess_volume(scan.image, scan.seg, SYNTHETIC_PREPROCESSING)

        assert BACKGROUND not in image[mask == 0]


class TestPreprocessingNumericsAreFrozen:
    # ------------------ golden volume ----------------

    # The synthetic scan of conftest.write_scan (24 x 20 x 16 voxels of 2 mm, RAS, a noisy 8 x 6 x 4
    # blob at [8:16, 7:13, 6:10] on a flat background, noise seed 0) preprocessed with
    # SYNTHETIC_PREPROCESSING. The expectations about the mask are worked out by hand: the blob plus
    # a margin of 4 mm = 2 voxels is cut out as [6:18, 5:15, 4:12], resampling 2 mm -> 2 mm changes
    # nothing, and centring 12 x 10 x 8 voxels in 16^3 pads 2, 3 and 4 voxels in front, so the blob
    # lands at [4:12, 5:11, 6:10].

    def test_the_mask_of_the_golden_volume_is_exactly_the_blob_in_its_computed_position(
        self, tmp_path: Path
    ) -> None:
        scan = write_scan(tmp_path, "golden")

        _, mask = preprocess_volume(scan.image, scan.seg, SYNTHETIC_PREPROCESSING)

        assert int(mask.sum()) == 8 * 6 * 4
        assert np.argwhere(mask).min(axis=0).tolist() == [4, 5, 6]
        assert np.argwhere(mask).max(axis=0).tolist() == [11, 10, 9]

    def test_the_intensities_of_the_golden_volume_have_not_changed(self, tmp_path: Path) -> None:
        scan = write_scan(tmp_path, "golden")

        image, mask = preprocess_volume(scan.image, scan.seg, SYNTHETIC_PREPROCESSING)

        assert image.shape == (16, 16, 16)
        assert image[mask > 0].mean() == pytest.approx(0.0, abs=1e-6)
        assert image[mask > 0].std() == pytest.approx(1.0, abs=1e-6)
        # If this fails because you changed the preprocessing numerics on purpose: bump
        # PIPELINE_VERSION in data/cache.py (so that every existing cache is rebuilt) and update
        # this checksum. If you did not mean to change them, you found a regression.
        assert (
            hashlib.sha256(image.astype(np.float16).tobytes()).hexdigest()
            == "1f741510c50923e1efa6a8502cf19ec854aa288d5bf3041c80b6eff93d40bf0b"
        )


class TestPreprocessSegmentation:
    def test_labels_land_on_the_same_voxels_as_the_cached_mask(self, tmp_path: Path) -> None:
        scan = write_scan(tmp_path, "sub-001_rec-mial", flip_x=True)

        labels = preprocess_segmentation(scan.seg, SYNTHETIC_PREPROCESSING)

        _, mask = preprocess_volume(scan.image, scan.seg, SYNTHETIC_PREPROCESSING)
        # The synthetic blob carries the tissue value 3.
        np.testing.assert_array_equal(labels, mask * 3)
        assert labels.dtype == np.uint8


class TestMaskTransform:
    def test_the_replaced_mask_decides_what_stays_visible(self, tmp_path: Path) -> None:
        scan = write_scan(tmp_path, "sub-001_rec-mial")

        image, mask = preprocess_volume(scan.image, scan.seg, SYNTHETIC_PREPROCESSING, np.ones_like)

        assert mask.sum() == 16**3
        assert image[mask == 1].mean() == pytest.approx(0.0, abs=1e-5)
