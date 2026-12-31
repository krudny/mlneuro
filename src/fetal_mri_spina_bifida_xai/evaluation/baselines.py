"""Single-variable and small-model baselines scored under the repeated cross-validation folds.

``cv_auc`` answers "how much of the task can these columns solve without looking at the brain":
a logistic regression is trained on the training part of every fold and scored on the held-out part,
exactly as an image model will be.
"""

import warnings
from collections.abc import Mapping, Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..data.splits import get_fold


def _model(numeric: Sequence[str], categorical: Sequence[str]) -> Pipeline:
    """A scaled / one-hot encoded logistic regression over the given columns."""
    encoders = []
    if numeric:
        encoders.append(("numeric", StandardScaler(), list(numeric)))
    if categorical:
        # A category that appears only in a held-out fold (a rare surgery status, say) becomes all
        # zeros instead of an error. No category is dropped: a redundant column does not matter for
        # a regularised logistic regression.
        encoders.append(("categorical", OneHotEncoder(handle_unknown="ignore"), list(categorical)))
    return make_pipeline(ColumnTransformer(encoders), LogisticRegression(max_iter=1000))


def cv_predictions(
    table: pd.DataFrame,
    folds: pd.DataFrame,
    columns: Sequence[str],
    categorical: Sequence[str] = (),
    *,
    label_column: str = "label",
) -> pd.DataFrame:
    """Out-of-fold probabilities of a logistic regression on ``columns``.

    Args:
        table: One row per subject with ``subject_id``, ``label_column`` and ``columns``.
        folds: The folds table (``subject_id, repeat, fold``).
        columns: The predictor columns.
        categorical: The subset of ``columns`` to one-hot encode; the others are standardised.
        label_column: The binary target column.

    Returns:
        ``subject_id, repeat, fold, label, prob`` for every held-out subject.

    Raises:
        ValueError: See :func:`fetal_mri_spina_bifida_xai.data.splits.get_fold`.
    """
    numeric = [c for c in columns if c not in categorical]
    parts = []
    for repeat in sorted(set(folds["repeat"])):
        for fold in sorted(set(folds.loc[folds["repeat"] == repeat, "fold"])):
            train, held_out = get_fold(table, folds, fold=fold, repeat=repeat)
            model = _model(numeric, categorical).fit(train[list(columns)], train[label_column])
            with warnings.catch_warnings():
                # Expected, and handled by ``handle_unknown="ignore"`` above.
                warnings.filterwarnings("ignore", message="Found unknown categories")
                probability = model.predict_proba(held_out[list(columns)])[:, 1]
            parts.append(
                pd.DataFrame(
                    {
                        "subject_id": held_out["subject_id"],
                        "repeat": repeat,
                        "fold": fold,
                        "label": held_out[label_column],
                        "prob": probability,
                    }
                )
            )
    return pd.concat(parts, ignore_index=True)


def cv_auc(
    table: pd.DataFrame,
    folds: pd.DataFrame,
    columns: Sequence[str],
    categorical: Sequence[str] = (),
    *,
    label_column: str = "label",
) -> npt.NDArray[np.float64]:
    """ROC-AUC of a logistic regression on ``columns`` for every fold of every repeat.

    Args:
        table: One row per subject with ``subject_id``, ``label_column`` and ``columns``.
        folds: The folds table (``subject_id, repeat, fold``).
        columns: The predictor columns.
        categorical: The subset of ``columns`` to one-hot encode; the others are standardised.
        label_column: The binary target column.

    Returns:
        One AUC per held-out fold, ordered by repeat and then fold.

    Raises:
        ValueError: If a fold's held-out part contains only one class (the AUC is undefined), or
            see :func:`fetal_mri_spina_bifida_xai.data.splits.get_fold`.
    """
    predictions = cv_predictions(table, folds, columns, categorical, label_column=label_column)
    return np.array(
        [
            roc_auc_score(part["label"], part["prob"])
            for _, part in predictions.groupby(["repeat", "fold"])
        ],
        dtype=np.float64,
    )


def auc_table(scores: Mapping[str, npt.NDArray[np.float64]]) -> pd.DataFrame:
    """Summarise the fold AUCs of several experiments.

    Args:
        scores: Experiment name -> the array returned by :func:`cv_auc`.

    Returns:
        One row per experiment (index ``predictors``) with the mean, the sample standard deviation
        over folds (0.0 if there is a single score: no spread can be estimated from one fold), the
        minimum and the maximum.
    """
    rows = {
        name: {
            "mean AUC": float(values.mean()),
            "std over folds": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "min": float(values.min()),
            "max": float(values.max()),
        }
        for name, values in scores.items()
    }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("predictors")
