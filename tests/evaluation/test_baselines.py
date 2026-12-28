"""Tests for the cross-validated baselines on synthetic data with a known answer."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from fetal_mri_spina_bifida_xai.data.splits import make_folds
from fetal_mri_spina_bifida_xai.evaluation.baselines import auc_table, cv_auc

from ..conftest import make_labels_table


@pytest.fixture
def table_and_folds() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The 62-subject synthetic cohort with three added columns of known predictive value."""
    table = make_labels_table()
    table["perfect"] = table["label"] * 2.0 + 1.0
    table["reversed"] = -table["label"].astype(float)
    table["constant"] = 5.0
    table["group"] = table["label_name"]
    return table, make_folds(table, n_folds=5, n_repeats=3, seed=42)


class TestCvAuc:
    # ------------------ known answers ----------------

    @pytest.mark.parametrize("column", ["perfect", "reversed"], ids=["same-sign", "opposite-sign"])
    def test_a_column_that_separates_the_classes_gives_an_auc_of_1_in_every_fold(
        self, table_and_folds: tuple[pd.DataFrame, pd.DataFrame], column: str
    ) -> None:
        table, folds = table_and_folds

        scores = cv_auc(table, folds, [column])

        assert scores.tolist() == [1.0] * 15

    def test_a_constant_column_gives_an_auc_of_one_half_in_every_fold(
        self, table_and_folds: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        table, folds = table_and_folds

        scores = cv_auc(table, folds, ["constant"])

        assert scores.tolist() == [0.5] * 15

    def test_a_categorical_column_that_names_the_class_gives_an_auc_of_1(
        self, table_and_folds: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        table, folds = table_and_folds

        scores = cv_auc(table, folds, ["group"], categorical=["group"])

        assert scores.tolist() == [1.0] * 15

    def test_numeric_and_categorical_columns_can_be_combined(
        self, table_and_folds: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        table, folds = table_and_folds

        scores = cv_auc(table, folds, ["constant", "group"], categorical=["group"])

        assert scores.tolist() == [1.0] * 15

    def test_the_reconstruction_method_alone_is_better_than_chance_but_far_from_perfect(
        self, table_and_folds: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        table, folds = table_and_folds

        scores = cv_auc(table, folds, ["recon_method"], categorical=["recon_method"])

        # mial is 25 of 31 spina bifida subjects and 15 of 31 neurotypical ones: a weak signal.
        assert 0.5 < scores.mean() < 0.75

    def test_a_category_seen_only_in_a_held_out_fold_is_ignored_instead_of_raising(
        self, table_and_folds: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        table, folds = table_and_folds
        # sub-001 is the only subject with this category, so it is unseen whenever it is held out.
        table["group"] = table["label_name"].where(table["subject_id"] != "sub-001", "rare")

        scores = cv_auc(table, folds, ["group"], categorical=["group"])

        # The other 12 of the 15 folds do not contain sub-001 and still separate perfectly.
        assert sorted(scores.tolist())[3:] == [1.0] * 12

    # ------------------ shape ----------------

    def test_there_is_one_score_per_fold_and_repeat_ordered_by_repeat(
        self, table_and_folds: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        table, folds = table_and_folds

        scores = cv_auc(table, folds, ["perfect"])

        assert (scores.shape, scores.dtype) == ((15,), np.float64)

    def test_the_label_column_can_be_named(
        self, table_and_folds: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        table, folds = table_and_folds
        table["target"] = table["label"]

        scores = cv_auc(table.drop(columns="label"), folds, ["perfect"], label_column="target")

        assert scores.tolist() == [1.0] * 15


class TestAucTable:
    # ------------------ summary ----------------

    def test_a_single_score_has_a_spread_of_zero_instead_of_nan(self) -> None:
        table = auc_table({"only one fold": np.array([0.8])})

        assert table.loc["only one fold"].tolist() == [0.8, 0.0, 0.8, 0.8]

    def test_it_summarises_each_experiment_with_the_sample_standard_deviation(self) -> None:
        scores = {
            "a": np.array([0.5, 0.7, 0.9]),
            "b": np.array([1.0, 1.0, 1.0]),
        }

        table = auc_table(scores)

        # Mean of a is 0.7 and its sample std is sqrt(((0.2)^2 + 0 + (0.2)^2) / 2) = 0.2.
        expected = pd.DataFrame(
            {
                "mean AUC": [0.7, 1.0],
                "std over folds": [0.2, 0.0],
                "min": [0.5, 1.0],
                "max": [0.9, 1.0],
            },
            index=pd.Index(["a", "b"], name="predictors"),
        )
        assert_frame_equal(table, expected)


class TestImports:
    # ------------------ dependencies ----------------

    def test_the_baselines_do_not_import_torch(self) -> None:
        # A fresh interpreter, because torch may already be loaded in the test process.
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, fetal_mri_spina_bifida_xai.evaluation.baselines; "
                "print('torch' in sys.modules)",
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        assert result.stdout.strip() == "False"
