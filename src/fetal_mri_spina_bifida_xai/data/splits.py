"""Subject-level cross-validation folds, stratified by class and reconstruction method."""

import logging
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .tables import require_columns

logger = logging.getLogger(__name__)

FOLD_COLUMNS = ["subject_id", "repeat", "fold"]

# A fold's mean gestational age further than this (weeks) from the overall mean is flagged.
GA_FLAG_WEEKS = 1.0


def make_folds(labels: pd.DataFrame, n_folds: int, n_repeats: int, seed: int) -> pd.DataFrame:
    """Assign every subject to one fold in each of ``n_repeats`` repetitions.

    Subjects are grouped (one subject never lands in two folds) and stratified by the combination
    of ``label`` and ``recon_method``, so every fold sees every combination. Repetition ``r`` is
    shuffled with ``seed + r``.

    Args:
        labels: A labels table with ``subject_id``, ``label`` and ``recon_method``; a subject may
            have several rows but must have the same label and method in all of them.
        n_folds: Number of folds K.
        n_repeats: Number of repetitions of the K-fold split.
        seed: Base random seed.

    Returns:
        One row per subject and repetition with the columns ``subject_id``, ``repeat`` and ``fold``
        (0..K-1), sorted by repeat and subject.

    Raises:
        ValueError: If a column is missing, a subject has inconsistent strata, a stratum has fewer
            subjects than folds, or the result fails :func:`validate_folds`.
    """
    require_columns(labels.columns, ("subject_id", "label", "recon_method"), "labels table")
    strata_of = _strata(labels)
    subjects = sorted(strata_of)
    stratum = [strata_of[s] for s in subjects]
    sizes = Counter(stratum)
    too_small = {f"{k[0]}/{k[1]}": n for k, n in sorted(sizes.items()) if n < n_folds}
    if too_small:
        raise ValueError(
            f"Strata (label/recon_method) with fewer subjects than folds ({n_folds}): {too_small}"
        )
    codes = np.array([f"{label}/{method}" for label, method in stratum])

    frames = []
    for repeat in range(n_repeats):
        splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed + repeat)
        fold = np.full(len(subjects), -1)
        for number, (_, held_out) in enumerate(splitter.split(subjects, codes, groups=subjects)):
            fold[held_out] = number
        frames.append(pd.DataFrame({"subject_id": subjects, "repeat": repeat, "fold": fold}))
    folds = pd.concat(frames, ignore_index=True)
    validate_folds(folds, labels, n_folds)
    return folds


def validate_folds(folds: pd.DataFrame, labels: pd.DataFrame, n_folds: int) -> None:
    """Check the invariants of a folds table against its labels table.

    In every repetition: each subject of ``labels`` appears exactly once, fold ids are
    0..``n_folds``-1, and every label/recon_method stratum is spread over the folds with counts
    differing by at most one.

    Args:
        folds: A table with the columns ``subject_id``, ``repeat`` and ``fold``.
        labels: The labels table the folds were made from.
        n_folds: Number of folds K.

    Raises:
        ValueError: On the first violated invariant, with the repetition and subjects involved.
    """
    strata_of = _strata(labels)
    expected = set(strata_of)
    for repeat in sorted(set(folds["repeat"])):
        part = folds[folds["repeat"] == repeat]
        ids: list[str] = part["subject_id"].tolist()
        assigned: list[int] = part["fold"].tolist()
        repeated = sorted(s for s, n in Counter(ids).items() if n > 1)
        if repeated:
            raise ValueError(f"Subjects appear more than once in repeat {repeat}: {repeated}")
        absent, unknown = sorted(expected - set(ids)), sorted(set(ids) - expected)
        if absent or unknown:
            raise ValueError(
                f"Repeat {repeat} lacks subjects {absent} and has unknown subjects {unknown}"
            )
        wrong = sorted(set(assigned) - set(range(n_folds)))
        if wrong:
            raise ValueError(f"Fold ids must be 0..{n_folds - 1}, got {wrong} in repeat {repeat}")
        per_cell = Counter((strata_of[s], f) for s, f in zip(ids, assigned, strict=True))
        for stratum in sorted(set(strata_of.values())):
            per_fold = [per_cell[(stratum, f)] for f in range(n_folds)]
            if max(per_fold) - min(per_fold) > 1:
                raise ValueError(
                    f"Stratum label={stratum[0]}, recon_method={stratum[1]} is unbalanced in "
                    f"repeat {repeat}: subjects per fold {per_fold}"
                )


def fold_summary(labels: pd.DataFrame, folds: pd.DataFrame, repeat: int = 0) -> pd.DataFrame:
    """Describe the validation part of every fold of one repetition.

    Args:
        labels: Labels table with ``subject_id``, ``label``, ``recon_method``,
            ``gestational_age_weeks`` and ``srr_quality``.
        folds: Output of :func:`make_folds`.
        repeat: Which repetition to describe.

    Returns:
        One row per fold, label and recon_method with the subject count ``n`` and the mean
        gestational age ``mean_ga`` and SRR quality ``mean_srr``, plus ``ga_flag``: True where the
        fold's mean gestational age over all its subjects is more than :data:`GA_FLAG_WEEKS` away
        from the mean over all subjects.
    """
    subjects = labels.drop_duplicates("subject_id")
    joined = folds[folds["repeat"] == repeat].merge(subjects, on="subject_id")
    overall = float(np.mean(subjects["gestational_age_weeks"].tolist()))
    per_fold: dict[int, list[float]] = {}
    cells: dict[tuple[int, int, str], list[tuple[float, float]]] = {}
    for row in joined.to_dict("records"):
        fold, ga = int(row["fold"]), float(row["gestational_age_weeks"])
        per_fold.setdefault(fold, []).append(ga)
        key = (fold, int(row["label"]), str(row["recon_method"]))
        cells.setdefault(key, []).append((ga, float(row["srr_quality"])))
    records = [
        {
            "fold": fold,
            "label": label,
            "recon_method": method,
            "n": len(values),
            "mean_ga": float(np.mean([ga for ga, _ in values])),
            "mean_srr": float(np.mean([srr for _, srr in values])),
            "ga_flag": abs(float(np.mean(per_fold[fold])) - overall) > GA_FLAG_WEEKS,
        }
        for (fold, label, method), values in sorted(cells.items())
    ]
    return pd.DataFrame(records)


def _strata(labels: pd.DataFrame) -> dict[str, tuple[int, str]]:
    """Map every subject to its (label, recon_method), rejecting subjects with two of them."""
    strata: dict[str, tuple[int, str]] = {}
    clashes: set[str] = set()
    for subject_id, label, method in zip(
        labels["subject_id"], labels["label"], labels["recon_method"], strict=True
    ):
        subject, value = str(subject_id), (int(label), str(method))
        if strata.setdefault(subject, value) != value:
            clashes.add(subject)
    if clashes:
        raise ValueError(f"Subjects with more than one label or method: {sorted(clashes)}")
    return strata


def get_fold(
    labels: pd.DataFrame, folds: pd.DataFrame, fold: int, repeat: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a labels table into the training and validation rows of one fold.

    Args:
        labels: The labels table.
        folds: The folds table (``subject_id, repeat, fold``).
        fold: The fold held out for validation.
        repeat: Which repetition of the cross-validation.

    Returns:
        ``(train, validation)``: the rows of ``labels`` outside and inside the fold, in the original
        order.

    Raises:
        ValueError: If the repetition or fold does not exist or a subject has no fold assignment.
    """
    part = folds[folds["repeat"] == repeat]
    if part.empty:
        raise ValueError(f"No folds for repeat {repeat}")
    assignment: dict[str, int] = dict(zip(part["subject_id"], part["fold"], strict=True))
    if fold not in set(assignment.values()):
        raise ValueError(f"No fold {fold} in repeat {repeat}")
    unassigned = sorted(set(labels["subject_id"]) - set(assignment))
    if unassigned:
        raise ValueError(f"Subjects without a fold in repeat {repeat}: {unassigned}")
    held_out = np.array([assignment[s] == fold for s in labels["subject_id"]])
    train = labels.iloc[np.flatnonzero(~held_out)].reset_index(drop=True)
    validation = labels.iloc[np.flatnonzero(held_out)].reset_index(drop=True)
    return train, validation
