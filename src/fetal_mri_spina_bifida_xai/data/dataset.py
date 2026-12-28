"""Torch dataset over labels.csv and the preprocessed cache."""

from collections.abc import Callable
from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..config import PreprocessingConfig
from .cache import cache_paths, config_fingerprint, read_cache_fingerprint
from .tables import require_columns


class Item(TypedDict):
    """One dataset item, as the contract documents it.

    Attributes:
        image: The cached, masked and z-scored volume, float32, shape ``[1, D, H, W]``.
        label: The class, 0 neurotypical or 1 spina bifida (a scalar long tensor).
        subject_id: The subject, for example ``sub-001``.
        ga: Gestational age in weeks.
    """

    image: torch.Tensor
    label: torch.Tensor
    subject_id: str
    ga: float


class FetalMRIDataset(Dataset[Item]):
    """One item per row of a labels table, read from the cache written by ``preprocess.py``.

    The cache holds the brain-masked, z-scored T2w image only; the segmentation never reaches the
    model. An item is ``{"image": FloatTensor[1, D, H, W], "label": LongTensor (scalar),
    "subject_id": str, "ga": float}``.
    """

    def __init__(
        self,
        labels: pd.DataFrame,
        processed_dir: Path,
        transform: Callable[[Item], Item] | None = None,
        *,
        preprocessing: PreprocessingConfig | None = None,
    ) -> None:
        """Index the cache files of the given rows.

        Args:
            labels: Rows of a labels table (all or one fold) with ``subject_id``, ``label``,
                ``gestational_age_weeks`` and ``image_path``.
            processed_dir: The cache folder (``paths.processed_dir``).
            transform: Dictionary transform applied to the item, for example from
                :mod:`transforms`; None returns the item as loaded.
            preprocessing: The settings the cache is expected to have been built with. If given,
                every cached volume must carry the matching fingerprint and every loaded array
                must have ``target_shape``, so a stale cache can never reach a model.

        Raises:
            ValueError: If a column is missing.
            FileNotFoundError: If a cached image of a row is missing; the message names the file.
            ValueError: If ``preprocessing`` is given and a volume was cached with other settings
                or has no metadata.
        """
        require_columns(
            labels.columns,
            ("subject_id", "label", "gestational_age_weeks", "image_path"),
            "labels table",
        )
        self._rows = labels.to_dict("records")
        self._cache = [cache_paths(processed_dir, str(row["image_path"])) for row in self._rows]
        absent = [c.image for c in self._cache if not c.image.is_file()]
        if absent:
            raise FileNotFoundError(f"Cached image not found: {absent[0]} ({len(absent)} missing)")
        self._transform = transform
        self._expected_shape = None if preprocessing is None else preprocessing.target_shape
        if preprocessing is not None:
            self._check_fingerprints(preprocessing)

    def _check_fingerprints(self, preprocessing: PreprocessingConfig) -> None:
        """Require every cached volume to come from the given preprocessing settings."""
        expected = config_fingerprint(preprocessing)
        for cached in self._cache:
            stored = read_cache_fingerprint(cached)
            if stored != expected:
                raise ValueError(
                    f"Cache of {cached.key} was built with other preprocessing settings "
                    f"(stored {stored}, configured {expected}); rerun `fmri preprocess`"
                )

    def __len__(self) -> int:
        """Return the number of rows."""
        return len(self._rows)

    def __getitem__(self, index: int) -> Item:
        """Load one subject.

        Args:
            index: Position in the labels table passed to the constructor.

        Returns:
            The item dictionary, after the transform if one was given.
        """
        row = self._rows[index]
        image_path = self._cache[index].image
        volume = np.load(image_path).astype(np.float32)
        if self._expected_shape is not None and volume.shape != self._expected_shape:
            raise ValueError(
                f"Cached image {image_path} has shape {volume.shape}, "
                f"expected {self._expected_shape}; rerun `fmri preprocess`"
            )
        item: Item = {
            "image": torch.from_numpy(volume).unsqueeze(0),
            "label": torch.tensor(int(row["label"]), dtype=torch.long),
            "subject_id": str(row["subject_id"]),
            "ga": float(row["gestational_age_weeks"]),
        }
        return item if self._transform is None else self._transform(item)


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
