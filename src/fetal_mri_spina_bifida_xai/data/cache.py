"""The preprocessing cache: file names, configuration fingerprint and batch processing.

Each volume is stored as ``<key>_image.npy`` (float16, masked and z-scored), ``<key>_mask.npy``
(uint8) and ``<key>_meta.json`` (fingerprint of the settings that produced them). The key is the
name of the raw image file without its NIfTI suffix.
"""

import hashlib
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd

from ..config import PreprocessingConfig
from .labels import resolve_path
from .preprocessing import Array, preprocess_volume
from .tables import require_columns

logger = logging.getLogger(__name__)

# Part of every cache fingerprint. Bump it whenever a change to the pipeline code alters the
# arrays written for the same settings (another interpolation, clipping, normalisation, ...):
# every cache built before is then treated as stale and rebuilt. The golden test
# ``TestPreprocessingNumericsAreFrozen`` in tests/data/test_preprocessing.py fails when the
# numerics change; when that is intended, bump this number and update its checksum.
PIPELINE_VERSION = 1


class Outcome(StrEnum):
    """What happened to one volume in :func:`preprocess_to_cache`."""

    PROCESSED = "processed"
    SKIPPED = "skipped"


@dataclass(frozen=True, slots=True)
class Record:
    """One volume to preprocess.

    Attributes:
        image_path: The T2w NIfTI file.
        seg_path: The segmentation NIfTI file, used only for the brain mask.
    """

    image_path: Path
    seg_path: Path


@dataclass(slots=True)
class BatchReport:
    """Result of :func:`preprocess_all`: keys per outcome and the error message of each failure."""

    processed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CachePaths:
    """The three cache files of one volume.

    Attributes:
        key: The raw image's file name without ``.nii``/``.nii.gz``, unique as long as names are.
        image: The cached image (``<key>_image.npy``).
        mask: The cached brain mask (``<key>_mask.npy``).
        meta: The fingerprint of the settings that produced them (``<key>_meta.json``).
    """

    key: str
    image: Path
    mask: Path
    meta: Path


def cache_paths(processed_dir: Path, image_path: Path | str) -> CachePaths:
    """Name the cache files of a volume: the one place that knows the naming scheme.

    Args:
        processed_dir: The cache folder (``paths.processed_dir``).
        image_path: Path of the raw image, absolute or relative; only its file name is used.

    Returns:
        The key and the three file paths.
    """
    name = Path(image_path).name
    key = next((name.removesuffix(s) for s in (".nii.gz", ".nii") if name.endswith(s)), name)
    return CachePaths(
        key=key,
        image=processed_dir / f"{key}_image.npy",
        mask=processed_dir / f"{key}_mask.npy",
        meta=processed_dir / f"{key}_meta.json",
    )


def records_from_labels(labels: pd.DataFrame, raw_dir: Path) -> list[Record]:
    """List the volumes of a labels table, with paths resolved against ``raw_dir``.

    Args:
        labels: A labels table with ``image_path`` and ``seg_path`` columns, relative to
            ``raw_dir``.
        raw_dir: The ``paths.raw_dir`` of the config on this machine.

    Returns:
        One record per row.

    Raises:
        ValueError: If a column is missing.
    """
    require_columns(labels.columns, ("image_path", "seg_path"), "labels table")
    return [
        Record(resolve_path(raw_dir, str(image)), resolve_path(raw_dir, str(seg)))
        for image, seg in zip(labels["image_path"], labels["seg_path"], strict=True)
    ]


def config_fingerprint(config: PreprocessingConfig) -> str:
    """Identify the settings (and pipeline version) that decide what a cached array contains.

    Args:
        config: Preprocessing settings.

    Returns:
        A short hex digest; equal settings give equal digests.
    """
    payload = json.dumps({"version": PIPELINE_VERSION, **asdict(config)}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def read_cache_fingerprint(paths: CachePaths) -> str | None:
    """Read the fingerprint stored with a cached volume.

    Args:
        paths: The cache files of the volume.

    Returns:
        The stored fingerprint, or None if the meta file is missing or damaged in any way (not
        readable, not text, not JSON, not an object, no fingerprint): a volume without a fingerprint
        is simply rebuilt.
    """
    try:
        return str(json.loads(paths.meta.read_text())["fingerprint"])
    # JSONDecodeError and UnicodeDecodeError are ValueErrors; valid JSON that is not an object
    # (``[]``, ``null``) fails the lookup with a TypeError.
    except (OSError, ValueError, TypeError, KeyError):
        return None


def _write_atomically(path: Path, write: Callable[[BinaryIO], object]) -> None:
    """Write through a temporary name and rename, so no reader ever sees half a file."""
    partial = path.with_name(path.name + ".partial")
    with partial.open("wb") as handle:
        write(handle)
    partial.replace(path)


def preprocess_to_cache(
    record: Record,
    out_dir: Path,
    config: PreprocessingConfig,
    mask_transform: Callable[[Array], Array] | None = None,
) -> Outcome:
    """Preprocess one volume into ``out_dir`` unless it is already cached with these settings.

    Every file is written under a temporary name and renamed, the meta file last: a volume counts
    as cached only when all three exist and the fingerprint matches, so neither an interrupted run
    nor a changed configuration leaves a volume that a rerun would wrongly skip.

    Args:
        record: The volume to process.
        out_dir: Cache directory; created if missing.
        config: Preprocessing settings.
        mask_transform: See :func:`preprocess_volume`. It is not part of the fingerprint, so
            every transform needs its own ``out_dir``.

    Returns:
        ``SKIPPED`` if the volume is cached with these settings, otherwise ``PROCESSED``.

    Raises:
        FileNotFoundError: If an input file is missing.
        ValueError: See :func:`preprocess_volume`.
    """
    paths = cache_paths(out_dir, record.image_path)
    fingerprint = config_fingerprint(config)
    stored = read_cache_fingerprint(paths)
    if paths.image.exists() and paths.mask.exists() and stored == fingerprint:
        return Outcome.SKIPPED
    if stored is not None and stored != fingerprint:
        logger.info("%s was cached with other settings (%s), reprocessing", paths.key, stored)
    image, mask = preprocess_volume(record.image_path, record.seg_path, config, mask_transform)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_atomically(paths.image, lambda f: np.save(f, image.astype(np.float16)))
    _write_atomically(paths.mask, lambda f: np.save(f, mask))
    meta = json.dumps({"fingerprint": fingerprint}).encode()
    _write_atomically(paths.meta, lambda f: f.write(meta))
    return Outcome.PROCESSED


def preprocess_all(
    records: Sequence[Record],
    out_dir: Path,
    config: PreprocessingConfig,
    mask_transform: Callable[[Array], Array] | None = None,
) -> BatchReport:
    """Preprocess many volumes; a failing one is recorded and the rest continue.

    Args:
        records: Volumes to process.
        out_dir: Cache directory.
        config: Preprocessing settings.
        mask_transform: See :func:`preprocess_to_cache`.

    Returns:
        Which keys were processed, skipped, and failed (with the error message).
    """
    report = BatchReport()
    for record in records:
        key = cache_paths(out_dir, record.image_path).key
        try:
            outcome = preprocess_to_cache(record, out_dir, config, mask_transform)
        except (FileNotFoundError, ValueError) as error:
            logger.warning("Preprocessing %s failed: %s", key, error)
            report.failed[key] = str(error)
            continue
        (report.processed if outcome is Outcome.PROCESSED else report.skipped).append(key)
    return report
