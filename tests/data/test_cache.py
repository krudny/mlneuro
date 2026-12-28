"""Tests for the preprocessing cache: keys, fingerprint, idempotence and batch reports."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal

from fetal_mri_spina_bifida_xai.config import PreprocessingConfig
from fetal_mri_spina_bifida_xai.data.cache import (
    BatchReport,
    CachePaths,
    Outcome,
    Record,
    cache_paths,
    config_fingerprint,
    preprocess_all,
    preprocess_to_cache,
    read_cache_fingerprint,
    records_from_labels,
)
from fetal_mri_spina_bifida_xai.data.preprocessing import (
    preprocess_volume,
)

from ..conftest import (
    SYNTHETIC_PREPROCESSING,
    truncate_file,
    write_scan,
)

# Contents of a meta file that must be treated as "no fingerprint": not JSON, JSON without the key,
# JSON that is not an object, and bytes that are not even text.
DAMAGED_META = [
    pytest.param(b"{not json", id="corrupt-json"),
    pytest.param(b"{}", id="no-fingerprint-key"),
    pytest.param(b"[]", id="json-list"),
    pytest.param(b"null", id="json-null"),
    pytest.param(b"\xff\xfe\x00\x80garbage", id="binary-garbage"),
]


class TestCachePaths:
    # ------------------ names ----------------

    @pytest.mark.parametrize(
        ("file_name", "expected"),
        [
            pytest.param("sub-001_rec-mial_T2w.nii.gz", "sub-001_rec-mial_T2w", id="gzipped"),
            pytest.param("sub-001_T2w.nii", "sub-001_T2w", id="plain-nifti"),
            pytest.param("scan.mgz", "scan.mgz", id="other-suffix-is-kept"),
        ],
    )
    def test_the_key_is_the_file_name_without_its_nifti_suffix(
        self, file_name: str, expected: str
    ) -> None:
        assert cache_paths(Path("some/dir"), Path("raw") / file_name).key == expected

    def test_the_three_files_are_named_after_the_key_in_the_cache_folder(self) -> None:
        paths = cache_paths(Path("cache"), "feta/sub-001/anat/sub-001_rec-mial_T2w.nii.gz")

        assert paths == CachePaths(
            key="sub-001_rec-mial_T2w",
            image=Path("cache/sub-001_rec-mial_T2w_image.npy"),
            mask=Path("cache/sub-001_rec-mial_T2w_mask.npy"),
            meta=Path("cache/sub-001_rec-mial_T2w_meta.json"),
        )


class TestPreprocessToCache:
    # ------------------ files ----------------

    def test_a_new_volume_is_stored_as_float16_image_and_uint8_mask(self, tmp_path: Path) -> None:
        scan = write_scan(tmp_path, "sub-001")
        out_dir = tmp_path / "processed"

        outcome = preprocess_to_cache(
            Record(scan.image, scan.seg), out_dir, SYNTHETIC_PREPROCESSING
        )

        image = np.load(out_dir / "sub-001_T2w_image.npy")
        mask = np.load(out_dir / "sub-001_T2w_mask.npy")
        assert outcome is Outcome.PROCESSED
        assert (image.shape, image.dtype) == ((16, 16, 16), np.float16)
        assert (mask.shape, mask.dtype) == ((16, 16, 16), np.uint8)
        assert sorted(p.name for p in out_dir.iterdir()) == [
            "sub-001_T2w_image.npy",
            "sub-001_T2w_mask.npy",
            "sub-001_T2w_meta.json",
        ]

    def test_the_stored_image_is_the_pipeline_output_rounded_to_float16(
        self, tmp_path: Path
    ) -> None:
        scan = write_scan(tmp_path, "sub-001")
        out_dir = tmp_path / "processed"

        preprocess_to_cache(Record(scan.image, scan.seg), out_dir, SYNTHETIC_PREPROCESSING)

        expected, _ = preprocess_volume(scan.image, scan.seg, SYNTHETIC_PREPROCESSING)
        assert_array_equal(np.load(out_dir / "sub-001_T2w_image.npy"), expected.astype(np.float16))

    # ------------------ idempotence ----------------

    def test_a_second_run_skips_the_volume_and_changes_no_byte(self, tmp_path: Path) -> None:
        scan = write_scan(tmp_path, "sub-001")
        out_dir = tmp_path / "processed"
        record = Record(scan.image, scan.seg)
        preprocess_to_cache(record, out_dir, SYNTHETIC_PREPROCESSING)
        before = {p.name: p.read_bytes() for p in out_dir.iterdir()}

        outcome = preprocess_to_cache(record, out_dir, SYNTHETIC_PREPROCESSING)

        assert outcome is Outcome.SKIPPED
        assert {p.name: p.read_bytes() for p in out_dir.iterdir()} == before

    def test_a_volume_with_only_its_image_file_is_processed_again(self, tmp_path: Path) -> None:
        scan = write_scan(tmp_path, "sub-001")
        out_dir = tmp_path / "processed"
        out_dir.mkdir()
        (out_dir / "sub-001_T2w_image.npy").write_bytes(b"left over from an interrupted run")

        outcome = preprocess_to_cache(
            Record(scan.image, scan.seg), out_dir, SYNTHETIC_PREPROCESSING
        )

        assert outcome is Outcome.PROCESSED
        assert np.load(out_dir / "sub-001_T2w_image.npy").shape == (16, 16, 16)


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
        record = Record(scan.image, scan.seg)
        preprocess_to_cache(record, out_dir, SYNTHETIC_PREPROCESSING)

        outcome = preprocess_to_cache(record, out_dir, changed)

        assert outcome is Outcome.PROCESSED
        assert np.load(out_dir / "sub-001_T2w_image.npy").shape == expected_shape
        assert read_cache_fingerprint(cache_paths(out_dir, scan.image)) == config_fingerprint(
            changed
        )

    def test_the_same_settings_skip_and_a_return_to_the_old_settings_reprocesses(
        self, tmp_path: Path
    ) -> None:
        scan = write_scan(tmp_path, "sub-001")
        out_dir = tmp_path / "processed"
        record = Record(scan.image, scan.seg)
        other = PreprocessingConfig((2.0, 2.0, 2.0), (12, 12, 12), 4.0, (0.5, 99.5))
        preprocess_to_cache(record, out_dir, SYNTHETIC_PREPROCESSING)
        preprocess_to_cache(record, out_dir, other)

        assert preprocess_to_cache(record, out_dir, other) is Outcome.SKIPPED
        assert preprocess_to_cache(record, out_dir, SYNTHETIC_PREPROCESSING) is Outcome.PROCESSED

    def test_a_cache_without_a_meta_file_counts_as_stale(self, tmp_path: Path) -> None:
        scan = write_scan(tmp_path, "sub-001")
        out_dir = tmp_path / "processed"
        record = Record(scan.image, scan.seg)
        preprocess_to_cache(record, out_dir, SYNTHETIC_PREPROCESSING)
        (out_dir / "sub-001_T2w_meta.json").unlink()

        assert preprocess_to_cache(record, out_dir, SYNTHETIC_PREPROCESSING) is Outcome.PROCESSED

    # ------------------ fingerprint ----------------

    def test_equal_settings_give_equal_fingerprints_and_any_change_gives_another(self) -> None:
        shifted = PreprocessingConfig((2.0, 2.0, 2.0), (16, 16, 17), 4.0, (0.5, 99.5))

        assert config_fingerprint(SYNTHETIC_PREPROCESSING) == config_fingerprint(
            PreprocessingConfig((2.0, 2.0, 2.0), (16, 16, 16), 4.0, (0.5, 99.5))
        )
        assert config_fingerprint(SYNTHETIC_PREPROCESSING) != config_fingerprint(shifted)

    def test_a_missing_meta_file_gives_no_fingerprint(self, tmp_path: Path) -> None:
        assert read_cache_fingerprint(cache_paths(tmp_path, "k.nii.gz")) is None

    @pytest.mark.parametrize("content", DAMAGED_META)
    def test_a_damaged_meta_file_gives_no_fingerprint(self, tmp_path: Path, content: bytes) -> None:
        (tmp_path / "k_meta.json").write_bytes(content)

        assert read_cache_fingerprint(cache_paths(tmp_path, "k.nii.gz")) is None

    @pytest.mark.parametrize("content", DAMAGED_META)
    def test_a_volume_with_a_damaged_meta_file_is_processed_again(
        self, tmp_path: Path, content: bytes
    ) -> None:
        scan = write_scan(tmp_path, "sub-001")
        out_dir = tmp_path / "processed"
        record = Record(scan.image, scan.seg)
        preprocess_to_cache(record, out_dir, SYNTHETIC_PREPROCESSING)
        cache_paths(out_dir, scan.image).meta.write_bytes(content)

        outcome = preprocess_to_cache(record, out_dir, SYNTHETIC_PREPROCESSING)

        assert outcome is Outcome.PROCESSED
        assert read_cache_fingerprint(cache_paths(out_dir, scan.image)) == config_fingerprint(
            SYNTHETIC_PREPROCESSING
        )


class TestPreprocessAll:
    # ------------------ report ----------------

    def test_a_missing_image_fails_alone_and_is_reported_by_name(self, tmp_path: Path) -> None:
        good = write_scan(tmp_path, "sub-001")
        also_good = write_scan(tmp_path, "sub-003", seed=3)
        missing = tmp_path / "sub-002_T2w.nii.gz"
        records = [
            Record(good.image, good.seg),
            Record(missing, good.seg),
            Record(also_good.image, also_good.seg),
        ]

        report = preprocess_all(records, tmp_path / "processed", SYNTHETIC_PREPROCESSING)

        assert report == BatchReport(
            processed=["sub-001_T2w", "sub-003_T2w"],
            skipped=[],
            failed={"sub-002_T2w": f"Image file not found: {missing}"},
        )

    def test_a_rerun_skips_what_is_done_and_retries_only_the_failures(self, tmp_path: Path) -> None:
        good = write_scan(tmp_path, "sub-001")
        late = tmp_path / "sub-002_T2w.nii.gz"
        records = [Record(good.image, good.seg), Record(late, good.seg)]
        out_dir = tmp_path / "processed"
        preprocess_all(records, out_dir, SYNTHETIC_PREPROCESSING)
        write_scan(tmp_path, "sub-002", seed=2)  # the missing image arrives

        report = preprocess_all(records, out_dir, SYNTHETIC_PREPROCESSING)

        assert report == BatchReport(processed=["sub-002_T2w"], skipped=["sub-001_T2w"], failed={})

    def test_a_truncated_image_fails_alone_and_the_other_volumes_are_still_processed(
        self, tmp_path: Path
    ) -> None:
        first = write_scan(tmp_path, "sub-001")
        broken = write_scan(tmp_path, "sub-002", seed=2)
        last = write_scan(tmp_path, "sub-003", seed=3)
        truncate_file(broken.image)
        records = [
            Record(first.image, first.seg),
            Record(broken.image, broken.seg),
            Record(last.image, last.seg),
        ]

        report = preprocess_all(records, tmp_path / "processed", SYNTHETIC_PREPROCESSING)

        assert (report.processed, report.skipped, list(report.failed)) == (
            ["sub-001_T2w", "sub-003_T2w"],
            [],
            ["sub-002_T2w"],
        )
        assert report.failed["sub-002_T2w"].startswith(
            f"Cannot read {broken.image} as a NIfTI image"
        )

    def test_a_value_error_is_also_recorded_as_a_failure(self, tmp_path: Path) -> None:
        a = write_scan(tmp_path, "a")
        b = write_scan(tmp_path, "b", shape=(30, 20, 16))

        report = preprocess_all(
            [Record(a.image, b.seg)], tmp_path / "processed", SYNTHETIC_PREPROCESSING
        )

        assert list(report.failed) == ["a_T2w"]
        assert report.failed["a_T2w"].startswith(f"Image {a.image} has shape (24, 20, 16)")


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
