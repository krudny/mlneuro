"""Tests for the participants table, sidecars, overrides and the small metadata rules."""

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


class TestApplyOverrides:
    # ------------------ values ----------------

    def test_each_allowed_field_is_replaced_for_its_subject_only(self) -> None:
        overrides = make_overrides(
            ("sub-006", "gestational_age_weeks", "24.9"),
            ("sub-002", "surgery_status", "pre"),
            ("sub-001", "manufacturer", "Siemens"),
        )

        table = apply_overrides(EXPECTED_LABELS, overrides)

        expected = EXPECTED_LABELS.copy()
        expected.loc[expected["subject_id"] == "sub-006", "gestational_age_weeks"] = 24.9
        expected.loc[expected["subject_id"] == "sub-002", "surgery_status"] = "pre"
        expected.loc[expected["subject_id"] == "sub-001", "manufacturer"] = "Siemens"
        assert_frame_equal(table, expected)

    def test_the_input_table_is_not_modified(self) -> None:
        before = EXPECTED_LABELS.copy()

        apply_overrides(EXPECTED_LABELS, make_overrides(("sub-001", "manufacturer", "Siemens")))

        assert_frame_equal(EXPECTED_LABELS, before)

    def test_no_overrides_leave_the_table_as_it_is(self) -> None:
        assert_frame_equal(apply_overrides(EXPECTED_LABELS, make_overrides()), EXPECTED_LABELS)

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
            apply_overrides(EXPECTED_LABELS, make_overrides(*rows))
