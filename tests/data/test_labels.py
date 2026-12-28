"""Tests for building labels.csv from a synthetic FeTA-like archive."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from fetal_mri_spina_bifida_xai.config import PROJECT_ROOT
from fetal_mri_spina_bifida_xai.data.labels import (
    LABEL_COLUMNS,
    LabelsResult,
    Sidecar,
    apply_overrides,
    build_labels,
    find_dataset_dir,
    is_oblique,
    read_labels,
    read_overrides,
    read_participants,
    read_sidecar,
    recon_method,
    resolve_path,
    surgery_status,
)
from fetal_mri_spina_bifida_xai.data.preprocessing import load_volume

from ..conftest import (
    DATASET_NAME,
    EXTENDED_HEADER,
    SIDECAR_WITH_TRAILING_COMMA,
    TILTED_SUBJECT,
)


def _path(subject: str, recon: str, kind: str) -> str:
    return f"{DATASET_NAME}/{subject}/anat/{subject}_rec-{recon}_{kind}.nii.gz"


def _row(
    subject: str,
    label: int,
    ga: float,
    conflict: bool,
    srr: float,
    recon: str,
    detail: str,
    surgery: str,
    qc: str = "",
) -> dict[str, object]:
    return {
        "subject_id": subject,
        "label": label,
        "label_name": "spina_bifida" if label else "neurotypical",
        "gestational_age_weeks": ga,
        "ga_conflict": conflict,
        "srr_quality": srr,
        "recon_method": recon,
        "manufacturer": "GE",
        "pathology_detail": detail,
        "surgery_status": surgery,
        "image_path": _path(subject, recon, "T2w"),
        "seg_path": _path(subject, recon, "dseg"),
        "qc_flag": qc,
    }


# What build_labels must return for the synthetic cohort in conftest.COHORT.
EXPECTED = pd.DataFrame(
    [
        _row("sub-001", 0, 28.0, False, 3.0, "mial", "", "none"),
        _row("sub-002", 1, 25.5, False, 2.33, "mial", "SB postop with heterotopia", "post"),
        _row("sub-003", 1, 24.9, True, 1.0, "irtk", "SB preop", "pre"),
        _row("sub-005", 1, 26.0, False, 2.0, "mial", "SB", "unknown"),
        _row("sub-006", 0, 30.1, False, 2.67, "irtk", "", "none"),
        _row("sub-007", 1, 21.5, False, 1.67, "mial", "", "unknown", "oblique_affine"),
    ],
    columns=pd.Index(LABEL_COLUMNS),
)


class TestReadParticipants:
    # ------------------ real layout ----------------

    def test_a_table_whose_header_ends_with_a_tab_is_read_by_column_name(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "participants.tsv"
        path.write_text(
            EXTENDED_HEADER + "\nsub-001\tSpina Bifida\t27.9\t2.33\t\n"
            "sub-002\tNeurotypical\t28.2\t3\tTesting data\n",
            encoding="utf-8",
        )

        table = read_participants(path)

        assert_frame_equal(
            table,
            pd.DataFrame(
                {
                    "participant_id": ["sub-001", "sub-002"],
                    "pathology": ["Spina Bifida", "Neurotypical"],
                    "gestational_age_weeks": [27.9, 28.2],
                    "srr_quality": [2.33, 3.0],
                    "free_text": ["", "Testing data"],
                }
            ),
        )

    def test_the_archive_table_without_optional_columns_gives_empty_values(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "participants.tsv"
        path.write_text(
            "participant_id\tPathology\tGestational age\nsub-001\tPathological\t27.9\n",
            encoding="utf-8",
        )

        table = read_participants(path)

        assert table["srr_quality"].isna().tolist() == [True]
        assert table["free_text"].tolist() == [""]

    def test_columns_are_found_by_name_not_by_position(self, tmp_path: Path) -> None:
        path = tmp_path / "participants.tsv"
        path.write_text(
            "Gestational age\tparticipant_id\tPathology\n27.9\tsub-001\tNeurotypical\n",
            encoding="utf-8",
        )

        table = read_participants(path)

        assert table.loc[0, "participant_id"] == "sub-001"
        assert table.loc[0, "gestational_age_weeks"] == 27.9

    # ------------------ errors ----------------

    def test_a_missing_file_is_reported_by_path(self, tmp_path: Path) -> None:
        missing = tmp_path / "participants.tsv"

        with pytest.raises(
            FileNotFoundError, match=re.escape(f"Participants table not found: {missing}")
        ):
            read_participants(missing)

    def test_an_empty_file_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "participants.tsv"
        path.write_text("")

        with pytest.raises(ValueError, match=re.escape(f"{path} is empty")):
            read_participants(path)

    def test_a_missing_required_column_is_named(self, tmp_path: Path) -> None:
        path = tmp_path / "participants.tsv"
        path.write_text("participant_id\tPathology\nsub-001\tNeurotypical\n")

        with pytest.raises(
            ValueError, match=re.escape(f"{path} is missing columns: ['Gestational age']")
        ):
            read_participants(path)

    def test_a_row_longer_than_the_header_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "participants.tsv"
        path.write_text(
            "participant_id\tPathology\tGestational age\nsub-001\tNeurotypical\t27.9\textra\n"
        )

        with pytest.raises(ValueError, match=re.escape("line 2 has 4 fields, header has 3")):
            read_participants(path)


class TestSurgeryStatus:
    # ------------------ mapping ----------------

    @pytest.mark.parametrize(
        ("label_name", "free_text", "expected"),
        [
            pytest.param("neurotypical", "", "none", id="neurotypical"),
            pytest.param("spina_bifida", "SB postop", "post", id="postop"),
            pytest.param(
                "spina_bifida", "SB postop with heterotopia", "post", id="postop-with-heterotopia"
            ),
            pytest.param(
                "spina_bifida",
                "SB postop with heterotopia (query vermis abnormality?)",
                "post",
                id="postop-with-query",
            ),
            pytest.param("spina_bifida", "SB preop", "pre", id="preop"),
            pytest.param("spina_bifida", "SB", "unknown", id="bare-SB-is-unknown"),
            pytest.param("spina_bifida", "", "unknown", id="no-remark-is-unknown"),
            pytest.param("spina_bifida", "Heterotopia", "unknown", id="other-remark-is-unknown"),
        ],
    )
    def test_only_what_the_remark_states_is_used(
        self, label_name: str, free_text: str, expected: str
    ) -> None:
        assert surgery_status(label_name, free_text) == expected


class TestReconMethod:
    # ------------------ names ----------------

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            pytest.param("sub-001_rec-mial_T2w.nii.gz", "mial", id="mial"),
            pytest.param("sub-060_rec-irtk_T2w.nii.gz", "irtk", id="irtk"),
        ],
    )
    def test_the_method_is_read_from_the_rec_entity(self, name: str, expected: str) -> None:
        assert recon_method(name) == expected

    def test_a_name_without_the_entity_is_rejected(self) -> None:
        with pytest.raises(
            ValueError,
            match=re.escape("Cannot read the reconstruction method from file name: sub-001_T2w"),
        ):
            recon_method("sub-001_T2w.nii.gz")


class TestIsOblique:
    # ------------------ affines ----------------

    @pytest.mark.parametrize(
        ("diagonal", "expected"),
        [
            pytest.param([0.5, 0.5, 0.5], False, id="ras"),
            pytest.param([-0.5, 0.5, 0.5], False, id="flipped-axis-is-not-oblique"),
            pytest.param([0.4, 0.5, 0.7], False, id="anisotropic-voxels"),
        ],
    )
    def test_an_axis_aligned_grid_is_not_oblique(
        self, diagonal: list[float], expected: bool
    ) -> None:
        assert is_oblique(np.diag([*diagonal, 1.0])) is expected

    @pytest.mark.parametrize(
        ("angle_deg", "expected"),
        [
            pytest.param(0.5, False, id="half-a-degree-is-within-tolerance"),
            pytest.param(5.0, True, id="five-degrees"),
            pytest.param(30.0, True, id="thirty-degrees-like-sub-011"),
        ],
    )
    def test_a_rotated_grid_is_oblique_beyond_the_tolerance(
        self, angle_deg: float, expected: bool
    ) -> None:
        angle = np.radians(angle_deg)
        affine = np.eye(4)
        affine[:2, :2] = 0.5 * np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )

        assert is_oblique(affine) is expected


class TestReadSidecar:
    # ------------------ parsing ----------------

    def test_valid_json_is_read_as_is(self, tmp_path: Path) -> None:
        path = tmp_path / "a.json"
        path.write_text('{"Manufacturer": "GE"}')

        assert read_sidecar(path) == Sidecar(data={"Manufacturer": "GE"}, repaired=False)

    def test_a_trailing_comma_is_repaired_and_the_file_is_left_alone(self, tmp_path: Path) -> None:
        path = tmp_path / "a.json"
        path.write_text(SIDECAR_WITH_TRAILING_COMMA)

        sidecar = read_sidecar(path)

        assert sidecar == Sidecar(data={"Modality": "MR", "Manufacturer": "GE"}, repaired=True)
        assert path.read_text() == SIDECAR_WITH_TRAILING_COMMA

    def test_a_missing_file_gives_an_empty_sidecar(self, tmp_path: Path) -> None:
        assert read_sidecar(tmp_path / "nope.json") == Sidecar(data={}, repaired=False)

    def test_content_that_is_not_json_is_rejected_naming_the_file(self, tmp_path: Path) -> None:
        path = tmp_path / "a.json"
        path.write_text("{not json")

        with pytest.raises(ValueError, match=re.escape(f"Sidecar {path} is not valid JSON")):
            read_sidecar(path)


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

        assert_frame_equal(result.table, EXPECTED)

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


class TestReadOverrides:
    # ------------------ file ----------------

    def test_comment_lines_are_skipped_and_values_are_trimmed(self, tmp_path: Path) -> None:
        path = tmp_path / "overrides.csv"
        path.write_text(
            "# a comment\nsubject_id,field,value,source\n"
            "# sub-001,surgery_status,post,example\n"
            "sub-006 , gestational_age_weeks , 24.9 , clinic\n"
        )

        assert_frame_equal(
            read_overrides(path),
            pd.DataFrame(
                {
                    "subject_id": ["sub-006"],
                    "field": ["gestational_age_weeks"],
                    "value": ["24.9"],
                    "source": ["clinic"],
                }
            ),
        )

    def test_a_header_only_file_gives_no_rows(self, tmp_path: Path) -> None:
        path = tmp_path / "overrides.csv"
        path.write_text("subject_id,field,value,source\n")

        assert read_overrides(path).empty

    def test_the_tracked_default_file_is_valid_and_empty(self) -> None:
        assert read_overrides(PROJECT_ROOT / "configs/metadata_overrides.csv").empty

    def test_a_missing_file_is_reported_by_path(self, tmp_path: Path) -> None:
        missing = tmp_path / "overrides.csv"

        with pytest.raises(
            FileNotFoundError, match=re.escape(f"Metadata overrides file not found: {missing}")
        ):
            read_overrides(missing)

    def test_a_wrong_header_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "overrides.csv"
        path.write_text("subject,field,value\n")

        with pytest.raises(
            ValueError,
            match=re.escape(f"{path} must start with the header subject_id,field,value,source"),
        ):
            read_overrides(path)


def _overrides(*rows: tuple[str, str, str]) -> pd.DataFrame:
    return pd.DataFrame(
        [[subject, field, value, "test"] for subject, field, value in rows],
        columns=pd.Index(["subject_id", "field", "value", "source"]),
    )


class TestApplyOverrides:
    # ------------------ values ----------------

    def test_each_allowed_field_is_replaced_for_its_subject_only(self) -> None:
        overrides = _overrides(
            ("sub-006", "gestational_age_weeks", "24.9"),
            ("sub-002", "surgery_status", "pre"),
            ("sub-001", "manufacturer", "Siemens"),
        )

        table = apply_overrides(EXPECTED, overrides)

        expected = EXPECTED.copy()
        expected.loc[expected["subject_id"] == "sub-006", "gestational_age_weeks"] = 24.9
        expected.loc[expected["subject_id"] == "sub-002", "surgery_status"] = "pre"
        expected.loc[expected["subject_id"] == "sub-001", "manufacturer"] = "Siemens"
        assert_frame_equal(table, expected)

    def test_the_input_table_is_not_modified(self) -> None:
        before = EXPECTED.copy()

        apply_overrides(EXPECTED, _overrides(("sub-001", "manufacturer", "Siemens")))

        assert_frame_equal(EXPECTED, before)

    def test_no_overrides_leave_the_table_as_it_is(self) -> None:
        assert_frame_equal(apply_overrides(EXPECTED, _overrides()), EXPECTED)

    # ------------------ errors ----------------

    @pytest.mark.parametrize(
        ("rows", "message"),
        [
            pytest.param(
                [("sub-001", "label", "1")],
                "Cannot override field 'label'; allowed: "
                "['gestational_age_weeks', 'surgery_status', 'manufacturer']",
                id="field-not-allowed",
            ),
            pytest.param(
                [("sub-081", "surgery_status", "post")],
                "Override for sub-081 but it is not in the labels table",
                id="unknown-subject",
            ),
            pytest.param(
                [("sub-002", "surgery_status", "postop")],
                "Invalid surgery_status 'postop' for sub-002; "
                "allowed: ['none', 'pre', 'post', 'unknown']",
                id="invalid-surgery-status",
            ),
            pytest.param(
                [("sub-006", "gestational_age_weeks", "late")],
                "Gestational age 'late' for sub-006 is not a number",
                id="age-not-a-number",
            ),
            pytest.param(
                [("sub-002", "surgery_status", "pre"), ("sub-002", "surgery_status", "post")],
                "Duplicate overrides for (subject, field): [['sub-002', 'surgery_status']]",
                id="same-field-twice",
            ),
        ],
    )
    def test_an_invalid_override_is_rejected_with_a_clear_message(
        self, rows: list[tuple[str, str, str]], message: str
    ) -> None:
        with pytest.raises(ValueError, match=re.escape(message)):
            apply_overrides(EXPECTED, _overrides(*rows))


class TestBuildLabelsWithOverrides:
    # ------------------ integration ----------------

    def test_overrides_are_applied_after_the_table_is_built_and_keep_the_conflict_flag(
        self, archive: tuple[Path, Path]
    ) -> None:
        raw_dir, extended = archive
        dataset = raw_dir / DATASET_NAME
        overrides = _overrides(("sub-003", "gestational_age_weeks", "22.9"))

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
        EXPECTED.to_csv(path, index=False)

        table = read_labels(path)

        assert_frame_equal(table, EXPECTED)
        assert table["qc_flag"].tolist() == ["", "", "", "", "", "oblique_affine"]
        assert table["pathology_detail"].tolist()[0] == ""

    def test_the_typed_columns_have_their_types(self, tmp_path: Path) -> None:
        path = tmp_path / "labels.csv"
        EXPECTED.to_csv(path, index=False)

        table = read_labels(path)

        assert [str(table[c].dtype) for c in ("label", "gestational_age_weeks", "srr_quality")] == [
            "int64",
            "float64",
            "float64",
        ]
        assert [str(table["ga_conflict"].dtype), table["ga_conflict"].tolist()[2]] == ["bool", True]

    def test_an_empty_rating_becomes_nan(self, tmp_path: Path) -> None:
        path = tmp_path / "labels.csv"
        EXPECTED.assign(srr_quality="").to_csv(path, index=False)

        assert read_labels(path)["srr_quality"].isna().tolist() == [True] * 6

    # ------------------ errors ----------------

    def test_a_missing_file_is_reported_by_path(self, tmp_path: Path) -> None:
        missing = tmp_path / "labels.csv"

        with pytest.raises(FileNotFoundError, match=re.escape(f"Labels file not found: {missing}")):
            read_labels(missing)

    def test_a_missing_column_is_named(self, tmp_path: Path) -> None:
        path = tmp_path / "labels.csv"
        EXPECTED.drop(columns=["qc_flag"]).to_csv(path, index=False)

        with pytest.raises(ValueError, match=re.escape(f"{path} is missing columns: ['qc_flag']")):
            read_labels(path)

    def test_a_conflict_flag_that_is_not_a_boolean_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "labels.csv"
        EXPECTED.assign(ga_conflict="yes").to_csv(path, index=False)

        with pytest.raises(
            ValueError, match=re.escape("ga_conflict must be True or False, got ['yes']")
        ):
            read_labels(path)
