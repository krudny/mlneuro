"""Metrics, their summary over folds and the tissue-volume baseline."""

import math

import pandas as pd
import pytest

from fetal_mri_spina_bifida_xai.data.features import FRACTION_COLUMNS, VOLUME_COLUMNS
from fetal_mri_spina_bifida_xai.evaluation.metrics import (
    classification_metrics,
    feature_baseline_predictions,
    summarize_fold_metrics,
)

# Eight subjects in two folds, each fold with two per class.
LABELS = pd.DataFrame(
    {"subject_id": [f"sub-{i:03d}" for i in range(1, 9)], "label": [0, 0, 1, 1] * 2}
)
FOLDS = pd.DataFrame({"subject_id": LABELS["subject_id"], "repeat": 0, "fold": [0] * 4 + [1] * 4})


def _features(value_per_label: tuple[float, float]) -> pd.DataFrame:
    values = [value_per_label[label] for label in LABELS["label"]]
    columns = dict.fromkeys([*VOLUME_COLUMNS, *FRACTION_COLUMNS], values)
    return pd.DataFrame({"subject_id": LABELS["subject_id"], **columns})


class TestClassificationMetrics:
    def test_hand_counted_values(self) -> None:
        # At 0.5: two hits, one miss, one false alarm, one correct rejection. Four of the six
        # (positive, negative) pairs are ranked correctly.
        metrics = classification_metrics([1, 1, 1, 0, 0], [0.9, 0.6, 0.2, 0.7, 0.1])

        assert metrics == pytest.approx(
            {
                "sensitivity": 2 / 3,
                "specificity": 1 / 2,
                "balanced_accuracy": 7 / 12,
                "f1": 2 / 3,
                "roc_auc": 2 / 3,
                "tn": 1,
                "fp": 1,
                "fn": 1,
                "tp": 2,
            }
        )

    def test_a_missing_class_leaves_the_undefined_values_nan(self) -> None:
        metrics = classification_metrics([0, 0], [0.1, 0.2])

        assert metrics == pytest.approx(
            {
                "sensitivity": math.nan,
                "specificity": 1.0,
                "balanced_accuracy": math.nan,
                "f1": math.nan,
                "roc_auc": math.nan,
                "tn": 2,
                "fp": 0,
                "fn": 0,
                "tp": 0,
            },
            nan_ok=True,
        )


class TestSummarizeFoldMetrics:
    def test_one_perfect_and_one_inverted_fold(self) -> None:
        predictions = pd.DataFrame(
            {
                "subject_id": ["a", "b", "c", "d"],
                "repeat": 0,
                "fold": [0, 0, 1, 1],
                "label": [1, 0, 1, 0],
                "prob": [0.9, 0.1, 0.2, 0.8],
            }
        )

        summary = summarize_fold_metrics(predictions)

        # Fold AUCs 1 and 0: mean 0.5, sample std sqrt(0.5). Pooled: 3 of 4 pairs are ordered.
        assert summary.loc["roc_auc"].tolist() == pytest.approx([0.5, math.sqrt(0.5), 0.75])
        assert summary.loc["tp"].tolist() == pytest.approx([0.5, math.sqrt(0.5), 1.0])

    def test_pooling_counts_a_repeated_subject_once(self) -> None:
        predictions = pd.DataFrame(
            {
                "subject_id": ["a", "b"] * 2,
                "repeat": [0, 0, 1, 1],
                "fold": 0,
                "label": [1, 0] * 2,
                "prob": [0.9, 0.2, 0.3, 0.1],
            }
        )

        summary = summarize_fold_metrics(predictions)

        # Averaged probabilities 0.6 and 0.15: one true positive, one true negative.
        assert summary.loc[["tp", "tn"], "pooled"].tolist() == [1, 1]


class TestFeatureBaselinePredictions:
    def test_uninformative_features_give_the_class_share(self) -> None:
        predictions = feature_baseline_predictions(LABELS, _features((5.0, 5.0)), FOLDS)

        assert predictions["prob"].tolist() == pytest.approx([0.5] * 8)

    def test_separating_features_rank_every_held_out_subject_correctly(self) -> None:
        predictions = feature_baseline_predictions(LABELS, _features((1.0, 9.0)), FOLDS)

        assert (predictions["prob"] > 0.5).astype(int).tolist() == predictions["label"].tolist()
        assert predictions["fold"].tolist() == [0] * 4 + [1] * 4
