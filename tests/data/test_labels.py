"""Tests for building labels.csv from a synthetic FeTA-like archive."""

from .conftest import EXPECTED_LABELS, make_overrides


import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from fetal_mri_spina_bifida_xai.config import PROJECT_ROOT
from fetal_mri_spina_bifida_xai.data.labels import LABEL_COLUMNS, LabelsResult, build_labels, find_dataset_dir, read_labels, resolve_path
from fetal_mri_spina_bifida_xai.data.metadata import Sidecar, apply_overrides, is_oblique, read_overrides, read_participants, read_sidecar, recon_method, surgery_status
from fetal_mri_spina_bifida_xai.data.preprocessing import load_volume

from ..conftest import (
    DATASET_NAME,
    EXTENDED_HEADER,
    SIDECAR_WITH_TRAILING_COMMA,
    TILTED_SUBJECT,
)


class TestResolvePath:
    # ------------------ paths ----------------

    def test_a_posix_relative_path_is_joined_to_the_raw_directory(self, tmp_path: Path) -> None:
        resolved = resolve_path(
            tmp_path / "raw", "feta_2.4/sub-001/anat/sub-001_rec-mial_T2w.nii.gz"
        )

        assert resolved == tmp_path / "raw" / "feta_2.4" / "sub-001" / "anat" / (
            "sub-001_rec-mial_T2w.nii.gz"
        )


class TestFindDatasetDir:
    # ------------------ discovery ----------------

    def test_the_folder_with_a_participants_table_is_found(self, tmp_path: Path) -> None:
        (tmp_path / "feta_2.4").mkdir()
        (tmp_path / "feta_2.4" / "participants.tsv").write_text("x")
        (tmp_path / "other").mkdir()

        assert find_dataset_dir(tmp_path) == tmp_path / "feta_2.4"

    def test_no_dataset_folder_is_an_error(self, tmp_path: Path) -> None:
        with pytest.raises(
            FileNotFoundError,
            match=re.escape(f"No dataset folder with a participants.tsv in {tmp_path}"),
        ):
            find_dataset_dir(tmp_path)

    def test_two_dataset_folders_are_an_error(self, tmp_path: Path) -> None:
        (tmp_path / "a").mkdir()
        (tmp_path / "a" / "participants.tsv").write_text("x")
        (tmp_path / "b").mkdir()
        (tmp_path / "b" / "participants.tsv").write_text("x")

        with pytest.raises(
            ValueError, match=re.escape(f"More than one dataset folder in {tmp_path}: ['a', 'b']")
        ):
            find_dataset_dir(tmp_path)


class TestBuildLabels:
    # ------------------ table ----------------

    def test_the_table_has_one_row_per_included_subject_with_every_column(
        self, archive: tuple[Path, Path]
    ) -> None:
        raw_dir, extended = archive
        dataset = raw_dir / DATASET_NAME

        result = build_labels(
            read_participants(extended),
            dataset,
            raw_dir,
            read_participants(dataset / "participants.tsv"),
        )

        assert_frame_equal(result.table, EXPECTED_LABELS)

    def test_exclusions_and_repairs_are_listed(self, archive: tuple[Path, Path]) -> None:
        raw_dir, extended = archive
        dataset = raw_dir / DATASET_NAME

        result = build_labels(
            read_participants(extended),
            dataset,
            raw_dir,
            read_participants(dataset / "participants.tsv"),
        )

        assert (
            result.excluded_other_pathology,
            result.excluded_not_in_archive,
            result.repaired_sidecars,
        ) == (
            ["sub-004"],
            ["sub-009", "sub-010"],
            ["sub-001", "sub-002", "sub-003", "sub-005", "sub-006", "sub-007"],
        )

    def test_a_valid_sidecar_without_a_manufacturer_gives_an_empty_manufacturer_and_no_repair(
        self, archive: tuple[Path, Path]
    ) -> None:
        raw_dir, extended = archive
        sidecar = raw_dir / DATASET_NAME / "sub-001" / "anat" / "sub-001_rec-mial_T2w.json"
        sidecar.write_text('{"Modality": "MR"}')

        result = build_labels(read_participants(extended), raw_dir / DATASET_NAME, raw_dir, None)

        assert result.table.loc[0, "manufacturer"] == ""
        assert "sub-001" not in result.repaired_sidecars

    def test_without_the_archive_table_no_age_conflict_is_flagged(
        self, archive: tuple[Path, Path]
    ) -> None:
        raw_dir, extended = archive

        result = build_labels(read_participants(extended), raw_dir / DATASET_NAME, raw_dir, None)

        assert result.table["ga_conflict"].tolist() == [False] * 6

    def test_the_tilted_scan_is_the_only_one_flagged_oblique(
        self, archive: tuple[Path, Path]
    ) -> None:
        raw_dir, extended = archive

        table = build_labels(
            read_participants(extended), raw_dir / DATASET_NAME, raw_dir, None
        ).table

        assert table.loc[table["qc_flag"] != "", "subject_id"].tolist() == [TILTED_SUBJECT]

    def test_the_written_paths_point_to_existing_files_when_resolved(
        self, archive: tuple[Path, Path]
    ) -> None:
        raw_dir, extended = archive

        table = build_labels(
            read_participants(extended), raw_dir / DATASET_NAME, raw_dir, None
        ).table

        resolved = [resolve_path(raw_dir, p) for p in [*table["image_path"], *table["seg_path"]]]
        assert all(p.is_file() for p in resolved)
        assert load_volume(resolved[0]).shape == (24, 20, 16)

    # ------------------ errors ----------------

    def test_a_missing_segmentation_of_an_included_subject_is_an_error_naming_it(
        self, archive: tuple[Path, Path]
    ) -> None:
        raw_dir, extended = archive
        (raw_dir / DATASET_NAME / "sub-001" / "anat" / "sub-001_rec-mial_dseg.nii.gz").unlink()

        with pytest.raises(
            FileNotFoundError, match=re.escape("Expected one dseg file for sub-001")
        ):
            build_labels(read_participants(extended), raw_dir / DATASET_NAME, raw_dir, None)

    def test_a_missing_image_of_an_included_subject_is_an_error_naming_it(
        self, archive: tuple[Path, Path]
    ) -> None:
        raw_dir, extended = archive
        (raw_dir / DATASET_NAME / "sub-002" / "anat" / "sub-002_rec-mial_T2w.nii.gz").unlink()

        with pytest.raises(FileNotFoundError, match=re.escape("Expected one T2w file for sub-002")):
            build_labels(read_participants(extended), raw_dir / DATASET_NAME, raw_dir, None)

    def test_a_missing_image_of_an_excluded_subject_is_not_an_error(
        self, archive: tuple[Path, Path]
    ) -> None:
        raw_dir, extended = archive
        (raw_dir / DATASET_NAME / "sub-004" / "anat" / "sub-004_rec-irtk_T2w.nii.gz").unlink()

        table = build_labels(
            read_participants(extended), raw_dir / DATASET_NAME, raw_dir, None
        ).table

        assert table["subject_id"].tolist() == [
            "sub-001",
            "sub-002",
            "sub-003",
            "sub-005",
            "sub-006",
            "sub-007",
        ]

    def test_a_duplicate_subject_is_an_error(self, archive: tuple[Path, Path]) -> None:
        raw_dir, extended = archive
        participants = read_participants(extended)
        participants = pd.concat([participants, participants.iloc[[0]]], ignore_index=True)

        with pytest.raises(ValueError, match=re.escape("Duplicate participant ids: ['sub-001']")):
            build_labels(participants, raw_dir / DATASET_NAME, raw_dir, None)

    def test_an_unknown_pathology_value_is_an_error(self, archive: tuple[Path, Path]) -> None:
        raw_dir, extended = archive
        participants = read_participants(extended)
        participants.loc[0, "pathology"] = "Chiari"

        with pytest.raises(ValueError, match=re.escape("Unknown Pathology values: ['Chiari']")):
            build_labels(participants, raw_dir / DATASET_NAME, raw_dir, None)

    def test_a_cohort_without_a_usable_subject_is_an_error(self, tmp_path: Path) -> None:
        dataset = tmp_path / "raw" / DATASET_NAME
        dataset.mkdir(parents=True)
        participants = pd.DataFrame(
            {
                "participant_id": ["sub-001"],
                "pathology": ["Pathological"],
                "gestational_age_weeks": [27.0],
                "srr_quality": [3.0],
                "free_text": [""],
            }
        )

        with pytest.raises(ValueError, match=re.escape("No neurotypical or spina bifida subject")):
            build_labels(participants, dataset, tmp_path / "raw", None)


class TestLabelsResult:
    # ------------------ defaults ----------------

    def test_a_new_result_has_empty_lists_that_are_not_shared(self) -> None:
        first, second = LabelsResult(pd.DataFrame()), LabelsResult(pd.DataFrame())

        first.excluded_not_in_archive.append("sub-009")

        assert second.excluded_not_in_archive == []


class TestBuildLabelsWithOverrides:
    # ------------------ integration ----------------

    def test_overrides_are_applied_after_the_table_is_built_and_keep_the_conflict_flag(
        self, archive: tuple[Path, Path]
    ) -> None:
        raw_dir, extended = archive
        dataset = raw_dir / DATASET_NAME
        overrides = make_overrides(("sub-003", "gestational_age_weeks", "22.9"))

        table = build_labels(
            read_participants(extended),
            dataset,
            raw_dir,
            read_participants(dataset / "participants.tsv"),
            overrides,
        ).table

        row = table.loc[table["subject_id"] == "sub-003"].iloc[0]
        assert (row["gestational_age_weeks"], row["ga_conflict"]) == (22.9, True)


class TestReadLabels:
    # ------------------ types and empty cells ----------------

    def test_a_written_table_is_read_back_unchanged_with_empty_text_kept_empty(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "labels.csv"
        EXPECTED_LABELS.to_csv(path, index=False)

        table = read_labels(path)

        assert_frame_equal(table, EXPECTED_LABELS)
        assert table["qc_flag"].tolist() == ["", "", "", "", "", "oblique_affine"]
        assert table["pathology_detail"].tolist()[0] == ""

    def test_the_typed_columns_have_their_types(self, tmp_path: Path) -> None:
        path = tmp_path / "labels.csv"
        EXPECTED_LABELS.to_csv(path, index=False)

        table = read_labels(path)

        assert [str(table[c].dtype) for c in ("label", "gestational_age_weeks", "srr_quality")] == [
            "int64",
            "float64",
            "float64",
        ]
        assert [str(table["ga_conflict"].dtype), table["ga_conflict"].tolist()[2]] == ["bool", True]

    def test_an_empty_rating_becomes_nan(self, tmp_path: Path) -> None:
        path = tmp_path / "labels.csv"
        EXPECTED_LABELS.assign(srr_quality="").to_csv(path, index=False)

        assert read_labels(path)["srr_quality"].isna().tolist() == [True] * 6

    # ------------------ errors ----------------

    def test_a_missing_file_is_reported_by_path(self, tmp_path: Path) -> None:
        missing = tmp_path / "labels.csv"

        with pytest.raises(FileNotFoundError, match=re.escape(f"Labels file not found: {missing}")):
            read_labels(missing)

    def test_a_missing_column_is_named(self, tmp_path: Path) -> None:
        path = tmp_path / "labels.csv"
        EXPECTED_LABELS.drop(columns=["qc_flag"]).to_csv(path, index=False)

        with pytest.raises(ValueError, match=re.escape(f"{path} is missing columns: ['qc_flag']")):
            read_labels(path)

    def test_a_conflict_flag_that_is_not_a_boolean_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "labels.csv"
        EXPECTED_LABELS.assign(ga_conflict="yes").to_csv(path, index=False)

        with pytest.raises(
            ValueError, match=re.escape("ga_conflict must be True or False, got ['yes']")
        ):
            read_labels(path)
