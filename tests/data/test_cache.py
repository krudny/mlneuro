"""Tests for the preprocessing cache: keys, fingerprint, idempotence and batch reports."""

import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from fetal_mri_spina_bifida_xai.config import PreprocessingConfig
from fetal_mri_spina_bifida_xai.data.cache import BatchReport, Outcome, Record, cache_key, config_fingerprint, preprocess_all, preprocess_to_cache, read_cache_fingerprint, records_from_labels
from fetal_mri_spina_bifida_xai.data.preprocessing import brain_bbox, crop_or_pad, load_volume, normalise, preprocess_volume, reorient_ras, resample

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
