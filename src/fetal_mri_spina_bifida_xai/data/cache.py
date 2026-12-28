"""The preprocessing cache: file names, configuration fingerprint and batch processing.

Each volume is stored as ``<key>_image.npy`` (float16, masked and z-scored), ``<key>_mask.npy``
(uint8) and ``<key>_meta.json`` (fingerprint of the settings that produced them).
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
from .preprocessing import preprocess_volume

logger = logging.getLogger(__name__)


# Bump when the pipeline code changes the arrays it writes for the same settings: every cache
# built before is then treated as stale.
PIPELINE_VERSION = 1


class Outcome(StrEnum):
    """What happened to one volume in :func:`preprocess_to_cache`."""

    PROCESSED = "processed"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class Record:
    """One volume to preprocess.

    Attributes:
        key: Cache key; the volume is stored as ``<key>_image.npy`` and ``<key>_mask.npy``.
        image_path: The T2w NIfTI file.
        seg_path: The segmentation NIfTI file, used only for the brain mask.
    """

    key: str
    image_path: Path
    seg_path: Path


@dataclass
class BatchReport:
    """Result of :func:`preprocess_all`: keys per outcome and the error message of each failure."""

    processed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)


def cache_key(image_path: Path) -> str:
    """Name a cached volume after its image file, without the ``.nii``/``.nii.gz`` suffix.

    Args:
        image_path: Path of the raw image.

    Returns:
        The file name without its NIfTI suffix, unique as long as file names are.
    """
    name = image_path.name
    for suffix in (".nii.gz", ".nii"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return image_path.stem


def records_from_labels(labels: pd.DataFrame, raw_dir: Path) -> list[Record]:
    """List the volumes of a labels table, with paths resolved against ``raw_dir``.

    Args:
        labels: A labels table with ``image_path`` and ``seg_path`` columns, relative to
            ``raw_dir``.
        raw_dir: The ``paths.raw_dir`` of the config on this machine.

    Returns:
        One record per row, keyed by :func:`cache_key` of the image.

    Raises:
        ValueError: If a column is missing.
    """
    missing = [c for c in ("image_path", "seg_path") if c not in labels.columns]
    if missing:
        raise ValueError(f"labels table is missing columns: {missing}")
    records = []
    for image, seg in zip(labels["image_path"], labels["seg_path"], strict=True):
        image_path = resolve_path(raw_dir, str(image))
        records.append(Record(cache_key(image_path), image_path, resolve_path(raw_dir, str(seg))))
    return records


def config_fingerprint(config: PreprocessingConfig) -> str:
    """Identify the settings (and pipeline version) that decide what a cached array contains.

    Args:
        config: Preprocessing settings.

    Returns:
        A short hex digest; equal settings give equal digests.
    """
    payload = json.dumps({"version": PIPELINE_VERSION, **asdict(config)}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def cache_meta_path(out_dir: Path, key: str) -> Path:
    """Path of the file that records which settings produced the cache of ``key``."""
    return out_dir / f"{key}_meta.json"


def read_cache_fingerprint(out_dir: Path, key: str) -> str | None:
    """Read the fingerprint stored with a cached volume.

    Args:
        out_dir: Cache directory.
        key: Cache key of the volume.

    Returns:
        The stored fingerprint, or None if the file is missing or unreadable.
    """
    try:
        return str(json.loads(cache_meta_path(out_dir, key).read_text())["fingerprint"])
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        return None


def _write_atomically(path: Path, write: Callable[[BinaryIO], object]) -> None:
    """Write through a temporary name and rename, so no reader ever sees half a file."""
    partial = path.with_name(path.name + ".partial")
    with partial.open("wb") as handle:
        write(handle)
    partial.replace(path)


def preprocess_to_cache(record: Record, out_dir: Path, config: PreprocessingConfig) -> Outcome:
    """Preprocess one volume into ``out_dir`` unless it is already cached with these settings.

    The image is stored as float16 (``<key>_image.npy``), the mask as uint8 (``<key>_mask.npy``)
    and the fingerprint of the settings in ``<key>_meta.json``. Every file is written under a
    temporary name and renamed, the meta file last: a volume counts as cached only when all three
    exist and the fingerprint matches, so neither an interrupted run nor a changed configuration
    leaves a volume that a rerun would wrongly skip.

    Args:
        record: The volume to process.
        out_dir: Cache directory; created if missing.
        config: Preprocessing settings.

    Returns:
        ``SKIPPED`` if the volume is cached with these settings, otherwise ``PROCESSED``.

    Raises:
        FileNotFoundError: If an input file is missing.
        ValueError: See :func:`preprocess_volume`.
    """
    image_out = out_dir / f"{record.key}_image.npy"
    mask_out = out_dir / f"{record.key}_mask.npy"
    fingerprint = config_fingerprint(config)
    stored = read_cache_fingerprint(out_dir, record.key)
    if image_out.exists() and mask_out.exists() and stored == fingerprint:
        return Outcome.SKIPPED
    if stored is not None and stored != fingerprint:
        logger.info("%s was cached with other settings (%s), reprocessing", record.key, stored)
    image, mask = preprocess_volume(record.image_path, record.seg_path, config)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_atomically(image_out, lambda f: np.save(f, image.astype(np.float16)))
    _write_atomically(mask_out, lambda f: np.save(f, mask))
    meta = json.dumps({"fingerprint": fingerprint}).encode()
    _write_atomically(cache_meta_path(out_dir, record.key), lambda f: f.write(meta))
    return Outcome.PROCESSED


def preprocess_all(
    records: Sequence[Record], out_dir: Path, config: PreprocessingConfig
) -> BatchReport:
    """Preprocess many volumes; a failing one is recorded and the rest continue.

    Args:
        records: Volumes to process.
        out_dir: Cache directory.
        config: Preprocessing settings.

    Returns:
        Which keys were processed, skipped, and failed (with the error message).
    """
    report = BatchReport()
    for record in records:
        try:
            outcome = preprocess_to_cache(record, out_dir, config)
        except (FileNotFoundError, ValueError) as error:
            logger.warning("Preprocessing %s failed: %s", record.key, error)
            report.failed[record.key] = str(error)
            continue
        (report.processed if outcome is Outcome.PROCESSED else report.skipped).append(record.key)
    return report
