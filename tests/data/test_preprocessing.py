"""Tests for the preprocessing pipeline on synthetic NIfTI volumes."""

import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from fetal_mri_spina_bifida_xai.config import PreprocessingConfig
from fetal_mri_spina_bifida_xai.data.preprocessing import (
    BatchReport,
    Outcome,
    Record,
    brain_bbox,
    cache_key,
    config_fingerprint,
    crop_or_pad,
    load_volume,
    normalise,
    preprocess_all,
    preprocess_to_cache,
    preprocess_volume,
    read_cache_fingerprint,
    records_from_labels,
    reorient_ras,
    resample,
)

from ..conftest import (
    BACKGROUND,
    BLOB_SLICES,
    SYNTHETIC_PREPROCESSING,
    SYNTHETIC_SHAPE,
    write_scan,
)


class TestCacheKey:
    # ------------------ names ----------------

    @pytest.mark.parametrize(
        ("file_name", "expected"),
        [
            pytest.param("sub-001_rec-mial_T2w.nii.gz", "sub-001_rec-mial_T2w", id="gzipped"),
            pytest.param("sub-001_T2w.nii", "sub-001_T2w", id="plain-nifti"),
            pytest.param("scan.mgz", "scan", id="other-suffix-falls-back-to-stem"),
        ],
    )
    def test_the_key_is_the_file_name_without_its_nifti_suffix(
        self, file_name: str, expected: str
    ) -> None:
        assert cache_key(Path("some/dir") / file_name) == expected


class TestLoadVolume:
    # ------------------ errors ----------------

    def test_a_missing_file_is_reported_by_its_path(self, tmp_path: Path) -> None:
        missing = tmp_path / "sub-404_T2w.nii.gz"

        with pytest.raises(FileNotFoundError, match=re.escape(f"Image file not found: {missing}")):
            load_volume(missing)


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


class TestPreprocessToCache:
    # ------------------ files ----------------

    def test_a_new_volume_is_stored_as_float16_image_and_uint8_mask(self, tmp_path: Path) -> None:
        scan = write_scan(tmp_path, "sub-001")
        out_dir = tmp_path / "processed"

        outcome = preprocess_to_cache(
            Record("sub-001", scan.image, scan.seg), out_dir, SYNTHETIC_PREPROCESSING
        )

        image = np.load(out_dir / "sub-001_image.npy")
        mask = np.load(out_dir / "sub-001_mask.npy")
        assert outcome is Outcome.PROCESSED
        assert (image.shape, image.dtype) == ((16, 16, 16), np.float16)
        assert (mask.shape, mask.dtype) == ((16, 16, 16), np.uint8)
        assert sorted(p.name for p in out_dir.iterdir()) == [
            "sub-001_image.npy",
            "sub-001_mask.npy",
            "sub-001_meta.json",
        ]

    def test_the_stored_image_is_the_pipeline_output_rounded_to_float16(
        self, tmp_path: Path
    ) -> None:
        scan = write_scan(tmp_path, "sub-001")
        out_dir = tmp_path / "processed"

        preprocess_to_cache(
            Record("sub-001", scan.image, scan.seg), out_dir, SYNTHETIC_PREPROCESSING
        )

        expected, _ = preprocess_volume(scan.image, scan.seg, SYNTHETIC_PREPROCESSING)
        assert_array_equal(np.load(out_dir / "sub-001_image.npy"), expected.astype(np.float16))

    # ------------------ idempotence ----------------

    def test_a_second_run_skips_the_volume_and_changes_no_byte(self, tmp_path: Path) -> None:
        scan = write_scan(tmp_path, "sub-001")
        out_dir = tmp_path / "processed"
        record = Record("sub-001", scan.image, scan.seg)
        preprocess_to_cache(record, out_dir, SYNTHETIC_PREPROCESSING)
        before = {p.name: p.read_bytes() for p in out_dir.iterdir()}

        outcome = preprocess_to_cache(record, out_dir, SYNTHETIC_PREPROCESSING)

        assert outcome is Outcome.SKIPPED
        assert {p.name: p.read_bytes() for p in out_dir.iterdir()} == before

    def test_a_volume_with_only_its_image_file_is_processed_again(self, tmp_path: Path) -> None:
        scan = write_scan(tmp_path, "sub-001")
        out_dir = tmp_path / "processed"
        out_dir.mkdir()
        (out_dir / "sub-001_image.npy").write_bytes(b"left over from an interrupted run")

        outcome = preprocess_to_cache(
            Record("sub-001", scan.image, scan.seg), out_dir, SYNTHETIC_PREPROCESSING
        )

        assert outcome is Outcome.PROCESSED
        assert np.load(out_dir / "sub-001_image.npy").shape == (16, 16, 16)


class TestCacheFingerprint:
    # ------------------ staleness ----------------

    @pytest.mark.parametrize(
        ("changed", "expected_shape"),
        [
            pytest.param(
                PreprocessingConfig((2.0, 2.0, 2.0), (12, 12, 12), 4.0, (0.5, 99.5)),
                (12, 12, 12),
                id="target-shape",
            ),
            pytest.param(
                PreprocessingConfig((4.0, 4.0, 4.0), (16, 16, 16), 4.0, (0.5, 99.5)),
                (16, 16, 16),
                id="target-spacing",
            ),
            pytest.param(
                PreprocessingConfig((2.0, 2.0, 2.0), (16, 16, 16), 8.0, (0.5, 99.5)),
                (16, 16, 16),
                id="margin",
            ),
            pytest.param(
                PreprocessingConfig((2.0, 2.0, 2.0), (16, 16, 16), 4.0, (1.0, 99.0)),
                (16, 16, 16),
                id="clip-percentiles",
            ),
        ],
    )
    def test_a_cache_built_with_other_settings_is_processed_again_and_overwritten(
        self, tmp_path: Path, changed: PreprocessingConfig, expected_shape: tuple[int, int, int]
    ) -> None:
        scan = write_scan(tmp_path, "sub-001")
        out_dir = tmp_path / "processed"
        record = Record("sub-001", scan.image, scan.seg)
        preprocess_to_cache(record, out_dir, SYNTHETIC_PREPROCESSING)

        outcome = preprocess_to_cache(record, out_dir, changed)

        assert outcome is Outcome.PROCESSED
        assert np.load(out_dir / "sub-001_image.npy").shape == expected_shape
        assert read_cache_fingerprint(out_dir, "sub-001") == config_fingerprint(changed)

    def test_the_same_settings_skip_and_a_return_to_the_old_settings_reprocesses(
        self, tmp_path: Path
    ) -> None:
        scan = write_scan(tmp_path, "sub-001")
        out_dir = tmp_path / "processed"
        record = Record("sub-001", scan.image, scan.seg)
        other = PreprocessingConfig((2.0, 2.0, 2.0), (12, 12, 12), 4.0, (0.5, 99.5))
        preprocess_to_cache(record, out_dir, SYNTHETIC_PREPROCESSING)
        preprocess_to_cache(record, out_dir, other)

        assert preprocess_to_cache(record, out_dir, other) is Outcome.SKIPPED
        assert preprocess_to_cache(record, out_dir, SYNTHETIC_PREPROCESSING) is Outcome.PROCESSED

    def test_a_cache_without_a_meta_file_counts_as_stale(self, tmp_path: Path) -> None:
        scan = write_scan(tmp_path, "sub-001")
        out_dir = tmp_path / "processed"
        record = Record("sub-001", scan.image, scan.seg)
        preprocess_to_cache(record, out_dir, SYNTHETIC_PREPROCESSING)
        (out_dir / "sub-001_meta.json").unlink()

        assert preprocess_to_cache(record, out_dir, SYNTHETIC_PREPROCESSING) is Outcome.PROCESSED

    # ------------------ fingerprint ----------------

    def test_equal_settings_give_equal_fingerprints_and_any_change_gives_another(self) -> None:
        shifted = PreprocessingConfig((2.0, 2.0, 2.0), (16, 16, 17), 4.0, (0.5, 99.5))

        assert config_fingerprint(SYNTHETIC_PREPROCESSING) == config_fingerprint(
            PreprocessingConfig((2.0, 2.0, 2.0), (16, 16, 16), 4.0, (0.5, 99.5))
        )
        assert config_fingerprint(SYNTHETIC_PREPROCESSING) != config_fingerprint(shifted)

    def test_a_missing_meta_file_gives_no_fingerprint(self, tmp_path: Path) -> None:
        assert read_cache_fingerprint(tmp_path, "k") is None

    @pytest.mark.parametrize(
        "content",
        [
            pytest.param("{not json", id="corrupt-json"),
            pytest.param("{}", id="no-fingerprint-key"),
        ],
    )
    def test_an_unreadable_meta_file_gives_no_fingerprint(
        self, tmp_path: Path, content: str
    ) -> None:
        (tmp_path / "k_meta.json").write_text(content)

        assert read_cache_fingerprint(tmp_path, "k") is None


class TestPreprocessAll:
    # ------------------ report ----------------

    def test_a_missing_image_fails_alone_and_is_reported_by_name(self, tmp_path: Path) -> None:
        good = write_scan(tmp_path, "sub-001")
        also_good = write_scan(tmp_path, "sub-003", seed=3)
        missing = tmp_path / "sub-002_T2w.nii.gz"
        records = [
            Record("sub-001", good.image, good.seg),
            Record("sub-002", missing, good.seg),
            Record("sub-003", also_good.image, also_good.seg),
        ]

        report = preprocess_all(records, tmp_path / "processed", SYNTHETIC_PREPROCESSING)

        assert report == BatchReport(
            processed=["sub-001", "sub-003"],
            skipped=[],
            failed={"sub-002": f"Image file not found: {missing}"},
        )

    def test_a_rerun_skips_what_is_done_and_retries_only_the_failures(self, tmp_path: Path) -> None:
        good = write_scan(tmp_path, "sub-001")
        late = tmp_path / "sub-002_T2w.nii.gz"
        records = [Record("sub-001", good.image, good.seg), Record("sub-002", late, good.seg)]
        out_dir = tmp_path / "processed"
        preprocess_all(records, out_dir, SYNTHETIC_PREPROCESSING)
        write_scan(tmp_path, "sub-002", seed=2)  # the missing image arrives

        report = preprocess_all(records, out_dir, SYNTHETIC_PREPROCESSING)

        assert report == BatchReport(processed=["sub-002"], skipped=["sub-001"], failed={})

    def test_a_value_error_is_also_recorded_as_a_failure(self, tmp_path: Path) -> None:
        a = write_scan(tmp_path, "a")
        b = write_scan(tmp_path, "b", shape=(30, 20, 16))

        report = preprocess_all(
            [Record("a", a.image, b.seg)], tmp_path / "processed", SYNTHETIC_PREPROCESSING
        )

        assert list(report.failed) == ["a"]
        assert report.failed["a"].startswith(f"Image {a.image} has shape (24, 20, 16)")


class TestRecordsFromLabels:
    # ------------------ records ----------------

    def test_paths_are_resolved_against_the_raw_directory_and_keyed_by_image_name(
        self, tmp_path: Path
    ) -> None:
        labels = pd.DataFrame(
            {
                "image_path": ["feta/sub-001/anat/sub-001_rec-mial_T2w.nii.gz"],
                "seg_path": ["feta/sub-001/anat/sub-001_rec-mial_dseg.nii.gz"],
            }
        )

        records = records_from_labels(labels, tmp_path / "raw")

        assert records == [
            Record(
                key="sub-001_rec-mial_T2w",
                image_path=tmp_path / "raw/feta/sub-001/anat/sub-001_rec-mial_T2w.nii.gz",
                seg_path=tmp_path / "raw/feta/sub-001/anat/sub-001_rec-mial_dseg.nii.gz",
            )
        ]

    def test_a_table_without_path_columns_is_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(
            ValueError,
            match=re.escape("labels table is missing columns: ['image_path', 'seg_path']"),
        ):
            records_from_labels(pd.DataFrame({"subject_id": ["sub-001"]}), tmp_path)
