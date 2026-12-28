"""Tests for the repeated, grouped, stratified cross-validation folds."""

import re

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from fetal_mri_spina_bifida_xai.data.splits import (
    fold_summary,
    get_fold,
    make_folds,
    validate_folds,
)

from ..conftest import make_labels_table


class TestMakeFolds:
    # ------------------ invariants ----------------

    @pytest.mark.parametrize(
        "repeat", [0, 1, 2], ids=["first-repeat", "second-repeat", "third-repeat"]
    )
    def test_every_subject_is_in_exactly_one_fold_in_each_repeat(self, repeat: int) -> None:
        labels = make_labels_table()

        folds = make_folds(labels, n_folds=5, n_repeats=3, seed=42)

        part = folds[folds["repeat"] == repeat]
        assert sorted(part["subject_id"]) == sorted(labels["subject_id"])

    def test_there_is_one_row_per_subject_and_repeat(self) -> None:
        folds = make_folds(make_labels_table(), n_folds=5, n_repeats=3, seed=42)

        assert len(folds) == 62 * 3

    def test_each_combination_of_label_and_method_is_spread_over_the_folds_as_evenly_as_possible(
        self,
    ) -> None:
        labels = make_labels_table()

        folds = make_folds(labels, n_folds=5, n_repeats=1, seed=42)

        joined = folds.merge(labels, on="subject_id")
        per_fold = joined.groupby(["label", "recon_method", "fold"]).size().unstack()
        # 15, 16, 25 and 6 subjects over 5 folds: 3 each; 3 and one fold with 4; 5 each; 1 and
        # one fold with 2.
        assert {key: sorted(row) for key, row in per_fold.iterrows()} == {
            (0, "irtk"): [3, 3, 3, 3, 4],
            (0, "mial"): [3, 3, 3, 3, 3],
            (1, "irtk"): [1, 1, 1, 1, 2],
            (1, "mial"): [5, 5, 5, 5, 5],
        }

    def test_fold_ids_run_from_0_to_k_minus_1(self) -> None:
        folds = make_folds(make_labels_table(), n_folds=4, n_repeats=1, seed=1)

        assert sorted(set(folds["fold"])) == [0, 1, 2, 3]

    def test_a_subject_with_two_volumes_gets_one_row_and_one_fold(self) -> None:
        labels = make_labels_table()
        twin = labels.iloc[[0]].copy()
        labels = pd.concat([labels, twin], ignore_index=True)

        folds = make_folds(labels, n_folds=5, n_repeats=1, seed=42)

        assert folds["subject_id"].tolist().count("sub-001") == 1
        assert len(folds) == 62

    # ------------------ determinism ----------------

    def test_the_same_seed_gives_the_same_folds(self) -> None:
        labels = make_labels_table()

        first = make_folds(labels, n_folds=5, n_repeats=3, seed=42)
        second = make_folds(labels, n_folds=5, n_repeats=3, seed=42)

        assert_frame_equal(first, second)

    def test_the_row_order_of_the_labels_does_not_change_the_folds(self) -> None:
        labels = make_labels_table()

        shuffled = labels.sample(frac=1.0, random_state=0)

        assert_frame_equal(
            make_folds(labels, n_folds=5, n_repeats=1, seed=42),
            make_folds(shuffled, n_folds=5, n_repeats=1, seed=42),
        )

    def test_another_seed_gives_other_folds(self) -> None:
        labels = make_labels_table()

        first = make_folds(labels, n_folds=5, n_repeats=1, seed=42)
        second = make_folds(labels, n_folds=5, n_repeats=1, seed=43)

        assert first["fold"].tolist() != second["fold"].tolist()

    def test_the_repeats_of_one_run_differ_from_each_other(self) -> None:
        folds = make_folds(make_labels_table(), n_folds=5, n_repeats=2, seed=42)

        first = folds[folds["repeat"] == 0]["fold"].tolist()
        second = folds[folds["repeat"] == 1]["fold"].tolist()
        assert first != second

    # ------------------ errors ----------------

    def test_a_missing_column_is_named(self) -> None:
        labels = make_labels_table().drop(columns=["recon_method"])

        with pytest.raises(
            ValueError, match=re.escape("labels table is missing columns: ['recon_method']")
        ):
            make_folds(labels, n_folds=5, n_repeats=1, seed=42)

    def test_a_subject_with_two_different_labels_is_rejected(self) -> None:
        labels = make_labels_table()
        clash = labels.iloc[[0]].copy()
        clash["label"] = 1
        labels = pd.concat([labels, clash], ignore_index=True)

        with pytest.raises(
            ValueError, match=re.escape("Subjects with more than one label or method: ['sub-001']")
        ):
            make_folds(labels, n_folds=5, n_repeats=1, seed=42)

    def test_a_stratum_smaller_than_the_number_of_folds_is_rejected_by_name(self) -> None:
        labels = make_labels_table({(0, "mial"): 10, (1, "mial"): 10, (1, "irtk"): 3})

        with pytest.raises(
            ValueError,
            match=re.escape(
                "Strata (label/recon_method) with fewer subjects than folds (5): {'1/irtk': 3}"
            ),
        ):
            make_folds(labels, n_folds=5, n_repeats=1, seed=42)


class TestValidateFolds:
    # ------------------ violations ----------------

    @staticmethod
    def _valid() -> tuple[pd.DataFrame, pd.DataFrame]:
        labels = make_labels_table({(0, "mial"): 4, (1, "mial"): 4})
        folds = pd.DataFrame(
            {
                "subject_id": labels["subject_id"],
                "repeat": 0,
                "fold": [0, 1, 0, 1, 0, 1, 0, 1],
            }
        )
        return labels, folds

    def test_a_valid_table_passes(self) -> None:
        labels, folds = self._valid()

        validate_folds(folds, labels, n_folds=2)

    def test_a_subject_in_two_folds_of_one_repeat_is_reported(self) -> None:
        labels, folds = self._valid()
        folds = pd.concat([folds, folds.iloc[[0]].assign(fold=1)], ignore_index=True)

        with pytest.raises(
            ValueError, match=re.escape("Subjects appear more than once in repeat 0: ['sub-001']")
        ):
            validate_folds(folds, labels, n_folds=2)

    def test_a_missing_subject_is_reported(self) -> None:
        labels, folds = self._valid()

        with pytest.raises(
            ValueError,
            match=re.escape("Repeat 0 lacks subjects ['sub-008'] and has unknown subjects []"),
        ):
            validate_folds(folds.iloc[:-1], labels, n_folds=2)

    def test_an_unknown_subject_is_reported(self) -> None:
        labels, folds = self._valid()
        folds.loc[0, "subject_id"] = "sub-999"

        with pytest.raises(
            ValueError,
            match=re.escape(
                "Repeat 0 lacks subjects ['sub-001'] and has unknown subjects ['sub-999']"
            ),
        ):
            validate_folds(folds, labels, n_folds=2)

    def test_a_fold_id_out_of_range_is_reported(self) -> None:
        labels, folds = self._valid()
        folds.loc[0, "fold"] = 5

        with pytest.raises(
            ValueError, match=re.escape("Fold ids must be 0..1, got [5] in repeat 0")
        ):
            validate_folds(folds, labels, n_folds=2)

    def test_a_stratum_that_differs_by_more_than_one_subject_between_folds_is_reported(
        self,
    ) -> None:
        labels, folds = self._valid()
        folds["fold"] = [0, 0, 0, 0, 0, 1, 0, 1]  # neurotypical: 4 vs 0 subjects per fold

        with pytest.raises(
            ValueError,
            match=re.escape(
                "Stratum label=0, recon_method=mial is unbalanced in repeat 0: "
                "subjects per fold [4, 0]"
            ),
        ):
            validate_folds(folds, labels, n_folds=2)


class TestFoldSummary:
    # ------------------ table ----------------

    def test_it_reports_count_and_means_per_fold_label_and_method(self) -> None:
        labels = pd.DataFrame(
            {
                "subject_id": ["a", "b", "c", "d"],
                "label": [0, 0, 1, 1],
                "recon_method": ["mial", "mial", "irtk", "irtk"],
                "gestational_age_weeks": [20.0, 22.0, 30.0, 32.0],
                "srr_quality": [1.0, 3.0, 2.0, 2.0],
            }
        )
        folds = pd.DataFrame(
            {"subject_id": ["a", "b", "c", "d"], "repeat": 0, "fold": [0, 1, 0, 1]}
        )

        summary = fold_summary(labels, folds)

        # Overall mean age 26. Fold 0 holds ages 20 and 30 (mean 25), fold 1 holds 22 and 32 (27):
        # both within a week of 26, so nothing is flagged.
        assert_frame_equal(
            summary,
            pd.DataFrame(
                {
                    "fold": [0, 0, 1, 1],
                    "label": [0, 1, 0, 1],
                    "recon_method": ["mial", "irtk", "mial", "irtk"],
                    "n": [1, 1, 1, 1],
                    "mean_ga": [20.0, 30.0, 22.0, 32.0],
                    "mean_srr": [1.0, 2.0, 3.0, 2.0],
                    "ga_flag": [False, False, False, False],
                }
            ),
            check_dtype=False,
        )

    def test_a_fold_whose_mean_age_is_far_from_the_overall_mean_is_flagged(self) -> None:
        labels = pd.DataFrame(
            {
                "subject_id": ["a", "b", "c", "d"],
                "label": [0, 0, 1, 1],
                "recon_method": ["mial"] * 4,
                "gestational_age_weeks": [20.0, 22.0, 30.0, 32.0],
                "srr_quality": [2.0] * 4,
            }
        )
        folds = pd.DataFrame(
            {"subject_id": ["a", "b", "c", "d"], "repeat": 0, "fold": [0, 0, 1, 1]}
        )

        summary = fold_summary(labels, folds)

        # Fold 0 has mean age 21 and fold 1 has 31, against an overall 26.
        assert summary["ga_flag"].tolist() == [True, True]


class TestGetFold:
    # ------------------ split ----------------

    def test_the_validation_rows_are_the_fold_and_the_training_rows_are_all_others(self) -> None:
        labels = make_labels_table({(0, "mial"): 3, (1, "mial"): 3})
        folds = pd.DataFrame(
            {
                "subject_id": labels["subject_id"].tolist() * 2,
                "repeat": [0] * 6 + [1] * 6,
                "fold": [0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0],
            }
        )

        train, validation = get_fold(labels, folds, fold=0, repeat=1)

        # In repeat 1 the subjects of fold 0 are sub-004, sub-005 and sub-006.
        assert validation["subject_id"].tolist() == ["sub-004", "sub-005", "sub-006"]
        assert train["subject_id"].tolist() == ["sub-001", "sub-002", "sub-003"]
        assert_frame_equal(validation, labels.iloc[3:].reset_index(drop=True))

    def test_the_parts_of_a_real_split_never_share_a_subject_and_cover_everyone(self) -> None:
        labels = make_labels_table()
        folds = make_folds(labels, n_folds=5, n_repeats=1, seed=42)

        train, validation = get_fold(labels, folds, fold=2, repeat=0)

        assert set(train["subject_id"]).isdisjoint(validation["subject_id"])
        assert sorted([*train["subject_id"], *validation["subject_id"]]) == sorted(
            labels["subject_id"]
        )

    # ------------------ errors ----------------

    @pytest.mark.parametrize(
        ("fold", "repeat", "message"),
        [
            pytest.param(0, 5, "No folds for repeat 5", id="unknown-repeat"),
            pytest.param(7, 0, "No fold 7 in repeat 0", id="unknown-fold"),
        ],
    )
    def test_an_unknown_repeat_or_fold_is_rejected(
        self, fold: int, repeat: int, message: str
    ) -> None:
        labels = make_labels_table({(0, "mial"): 2})
        folds = pd.DataFrame({"subject_id": labels["subject_id"], "repeat": 0, "fold": [0, 1]})

        with pytest.raises(ValueError, match=re.escape(message)):
            get_fold(labels, folds, fold=fold, repeat=repeat)

    def test_a_subject_without_a_fold_is_rejected(self) -> None:
        labels = make_labels_table({(0, "mial"): 3})
        folds = pd.DataFrame({"subject_id": ["sub-001", "sub-002"], "repeat": 0, "fold": [0, 1]})

        with pytest.raises(
            ValueError, match=re.escape("Subjects without a fold in repeat 0: ['sub-003']")
        ):
            get_fold(labels, folds, fold=0, repeat=0)
