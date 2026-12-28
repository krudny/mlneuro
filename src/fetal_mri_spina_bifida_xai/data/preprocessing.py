"""Turn a raw T2w volume and its segmentation into a cached, normalised training volume.

The segmentation is used only to find the brain (voxels > 0): its bounding box and the mask inside
which intensities are normalised. Its tissue labels never reach the image.
"""

import hashlib
import json
import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import BinaryIO

import nibabel as nib
import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import ndimage

from ..config import PreprocessingConfig
from .labels import resolve_path

logger = logging.getLogger(__name__)

# Bump when the pipeline code changes the arrays it writes for the same settings: every cache
# built before is then treated as stale.
PIPELINE_VERSION = 1

Array = npt.NDArray[np.floating] | npt.NDArray[np.integer] | npt.NDArray[np.bool_]
Slices = tuple[slice, slice, slice]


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


def load_volume(path: Path) -> nib.Nifti1Image:
    """Load a NIfTI file.

    Args:
        path: The file to read.

    Returns:
        The image, not yet reoriented.

    Raises:
        FileNotFoundError: If ``path`` does not exist; the message names it.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    return nib.load(path)  # pyright: ignore[reportReturnType]


def reorient_ras(image: nib.Nifti1Image) -> nib.Nifti1Image:
    """Reorient an image to the closest RAS+ orientation (axes flipped or swapped, no resampling).

    Args:
        image: Image in any orientation.

    Returns:
        The image whose array axes run towards right, anterior, superior.
    """
    return nib.as_closest_canonical(image)  # pyright: ignore[reportReturnType]


def brain_bbox(mask: Array, spacing: Sequence[float], margin_mm: float) -> Slices:
    """Bounding box of the non-zero voxels of a mask, grown by a margin and clipped to the array.

    Args:
        mask: 3D array; voxels > 0 are brain.
        spacing: Voxel size per axis in mm.
        margin_mm: Margin added on every side, rounded up to whole voxels per axis.

    Returns:
        One slice per axis.

    Raises:
        ValueError: If the mask has no foreground voxel.
    """
    foreground = np.argwhere(np.asarray(mask) > 0)
    if foreground.size == 0:
        raise ValueError("Segmentation has no foreground voxel, cannot locate the brain")
    low, high = foreground.min(axis=0), foreground.max(axis=0)
    slices: list[slice] = []
    for axis in range(3):
        margin = math.ceil(margin_mm / spacing[axis])
        start = max(int(low[axis]) - margin, 0)
        stop = min(int(high[axis]) + margin + 1, mask.shape[axis])
        slices.append(slice(start, stop))
    return slices[0], slices[1], slices[2]


def resample(
    volume: Array, spacing: Sequence[float], target_spacing: Sequence[float], order: int
) -> npt.NDArray[np.float32]:
    """Resample a volume to a new voxel size; the physical extent is kept.

    Args:
        volume: 3D array.
        spacing: Current voxel size per axis in mm.
        target_spacing: Wanted voxel size per axis in mm.
        order: Spline order: 1 (linear) for intensities, 0 (nearest) for masks.

    Returns:
        The resampled array of shape ``round(shape * spacing / target_spacing)``, at least 1
        voxel per axis.
    """
    shape = np.array(volume.shape)
    new_shape = np.maximum(np.round(shape * np.asarray(spacing) / np.asarray(target_spacing)), 1)
    # grid_mode treats voxels as cells, so a 2 mm voxel splits cleanly into two 1 mm voxels.
    zoomed = ndimage.zoom(
        np.asarray(volume, dtype=np.float32),
        new_shape / shape,
        order=order,
        mode="nearest",
        grid_mode=True,
    )
    return np.asarray(zoomed, dtype=np.float32)


def crop_or_pad(volume: Array, shape: Sequence[int]) -> npt.NDArray[np.float32]:
    """Centre-crop or zero-pad every axis to ``shape``.

    Args:
        volume: 3D array.
        shape: Wanted size per axis.

    Returns:
        A float32 array of exactly ``shape``; padding is 0. An odd surplus or deficit puts the
        extra voxel at the end.
    """
    out = np.zeros(tuple(shape), dtype=np.float32)
    source: list[slice] = []
    target: list[slice] = []
    for size, wanted in zip(volume.shape, shape, strict=True):
        if size >= wanted:
            start = (size - wanted) // 2
            source.append(slice(start, start + wanted))
            target.append(slice(0, wanted))
        else:
            start = (wanted - size) // 2
            source.append(slice(0, size))
            target.append(slice(start, start + size))
    out[tuple(target)] = np.asarray(volume)[tuple(source)]
    return out


def normalise(
    image: Array, mask: Array, clip_percentiles: tuple[float, float]
) -> npt.NDArray[np.float32]:
    """Clip to percentiles and z-score inside the brain mask; everything outside becomes 0.

    Statistics come from the masked voxels only, so the (arbitrary) background and padding do not
    shift the brain's intensity scale.

    Args:
        image: 3D intensity array.
        mask: 3D array of the same shape; voxels > 0 are brain.
        clip_percentiles: Lower and upper percentile for clipping.

    Returns:
        A float32 array with mean 0 and std 1 inside the mask and 0 outside.

    Raises:
        ValueError: If the shapes differ, the mask is empty, or the masked intensities are constant.
    """
    if image.shape != mask.shape:
        raise ValueError(f"Image shape {image.shape} differs from mask shape {mask.shape}")
    inside = np.asarray(mask) > 0
    if not inside.any():
        raise ValueError("Mask is empty, nothing to normalise")
    values = np.asarray(image, dtype=np.float64)[inside]
    low, high = np.percentile(values, clip_percentiles)
    clipped = np.clip(values, low, high)
    std = clipped.std()
    if std == 0:
        raise ValueError("Intensities inside the mask are constant, cannot compute a z-score")
    out = np.zeros(image.shape, dtype=np.float32)
    out[inside] = ((clipped - clipped.mean()) / std).astype(np.float32)
    return out


def preprocess_volume(
    image_path: Path, seg_path: Path, config: PreprocessingConfig
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.uint8]]:
    """Run the whole pipeline on one volume.

    Order: load, reorient to RAS, crop to the brain bounding box plus margin, resample, centre
    crop/pad to the target shape, normalise inside the brain mask.

    Args:
        image_path: Raw T2w NIfTI.
        seg_path: Segmentation NIfTI on the same voxel grid; voxels > 0 are brain.
        config: Target spacing, shape, margin and clipping percentiles.

    Returns:
        The normalised image (float32) and the brain mask (uint8, 0/1), both of
        ``config.target_shape``.

    Raises:
        FileNotFoundError: If either file is missing.
        ValueError: If image and segmentation shapes differ, the segmentation is empty, or the
            brain does not fit in the target shape (it would be cut off).
    """
    image = reorient_ras(load_volume(image_path))
    seg = reorient_ras(load_volume(seg_path))
    if image.shape != seg.shape:
        raise ValueError(
            f"Image {image_path} has shape {image.shape} but segmentation {seg_path} "
            f"has shape {seg.shape}"
        )
    spacing = [float(z) for z in image.header.get_zooms()[:3]]  # pyright: ignore[reportAttributeAccessIssue]
    image_data = np.asanyarray(image.dataobj, dtype=np.float32)
    mask_data = (np.asanyarray(seg.dataobj) > 0).astype(np.float32)

    box = brain_bbox(mask_data, spacing, config.bbox_margin_mm)
    resampled_image = resample(image_data[box], spacing, config.target_spacing_mm, order=1)
    resampled_mask = resample(mask_data[box], spacing, config.target_spacing_mm, order=0)

    fitted_image = crop_or_pad(resampled_image, config.target_shape)
    fitted_mask = crop_or_pad(resampled_mask, config.target_shape)
    if fitted_mask.sum() < resampled_mask.sum():
        raise ValueError(
            f"The brain of {image_path} does not fit in target shape {config.target_shape} "
            f"at {config.target_spacing_mm} mm; it would be cut off"
        )
    normalised = normalise(fitted_image, fitted_mask, config.clip_percentiles)
    return normalised, fitted_mask.astype(np.uint8)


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
