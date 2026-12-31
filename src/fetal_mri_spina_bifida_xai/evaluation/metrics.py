"""Classification metrics and the tissue-volume baseline."""

import math

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

from ..data.features import FRACTION_COLUMNS, VOLUME_COLUMNS
from .baselines import cv_predictions


def _ratio(part: float, whole: float) -> float:
    return part / whole if whole else math.nan


def classification_metrics(
    y_true: npt.ArrayLike, y_prob: npt.ArrayLike, threshold: float = 0.5
) -> dict[str, float]:
    """Metrics of one set of predictions; spina bifida (1) is the positive class.

    Args:
        y_true: True labels, 0 or 1.
        y_prob: Predicted probabilities of class 1.
        threshold: Probabilities at or above it count as positive.

    Returns:
        ``sensitivity, specificity, balanced_accuracy, f1, roc_auc, tn, fp, fn, tp``; a value
        that is undefined for the data (a missing class) is NaN.
    """
    truth = np.asarray(y_true, dtype=int)
    prob = np.asarray(y_prob, dtype=float)
    predicted = (prob >= threshold).astype(int)
    counts = np.asarray(confusion_matrix(truth, predicted, labels=[0, 1])).ravel()
    tn, fp, fn, tp = (int(v) for v in counts.tolist())
    sensitivity = _ratio(tp, tp + fn)
    specificity = _ratio(tn, tn + fp)
    both = len(set(truth.tolist())) == 2
    return {
        "sensitivity": sensitivity,
        "specificity": specificity,
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "roc_auc": float(np.mean(roc_auc_score(truth, prob))) if both else math.nan,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def summarize_fold_metrics(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """Spread over folds and metrics of the pooled out-of-fold predictions.

    For the pooled column a subject's probabilities are first averaged over the repeats, so every
    subject counts once.

    Args:
        predictions_df: ``subject_id, repeat, fold, label, prob``.

    Returns:
        One row per metric with ``mean`` and ``std`` over the folds and ``pooled``.
    """
    per_fold = pd.DataFrame(
        [
            classification_metrics(part["label"], part["prob"])
            for _, part in predictions_df.groupby(["repeat", "fold"])
        ]
    )
    subjects = pd.DataFrame(
        predictions_df.groupby("subject_id", as_index=False).agg({"label": "first", "prob": "mean"})
    )
    pooled = classification_metrics(subjects["label"], subjects["prob"])
    return pd.DataFrame(
        {"mean": per_fold.mean(), "std": per_fold.std(), "pooled": pd.Series(pooled)}
    ).rename_axis("metric")


def feature_baseline_predictions(
    labels_df: pd.DataFrame, features_df: pd.DataFrame, folds_df: pd.DataFrame
) -> pd.DataFrame:
    """Logistic regression on tissue volumes and fractions, under the shared folds.

    Args:
        labels_df: Labels table with ``subject_id`` and ``label``.
        features_df: ``features.csv``.
        folds_df: The folds table.

    Returns:
        ``subject_id, repeat, fold, label, prob``.
    """
    table = labels_df[["subject_id", "label"]].merge(features_df, on="subject_id")
    return cv_predictions(table, folds_df, [*VOLUME_COLUMNS, *FRACTION_COLUMNS])
