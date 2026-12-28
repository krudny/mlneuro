"""Build and read ``labels.csv``: one row per subject with its class, confounders and file paths.

The diagnosis comes from ``data/participants.tsv`` (the extended table with spina bifida); the
archive's own ``participants.tsv`` is only compared against it for gestational age.
"""

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import nibabel as nib
import numpy as np
import numpy.typing as npt
import pandas as pd

from .metadata import (
    LABEL_CODES,
    LABEL_NAMES,
    apply_overrides,
    is_oblique,
    read_sidecar,
    recon_method,
    surgery_status,
)

logger = logging.getLogger(__name__)


# Columns of labels.csv, in order; the contract that the folds, Dataset and features build on.
LABEL_COLUMNS = [
    "subject_id",
    "label",
    "label_name",
    "gestational_age_weeks",
    "ga_conflict",
    "srr_quality",
    "recon_method",
    "manufacturer",
    "pathology_detail",
    "surgery_status",
    "image_path",
    "seg_path",
    "qc_flag",
]
OBLIQUE_FLAG = "oblique_affine"


@dataclass
class LabelsResult:
    """The labels table together with what was left out and why.

    Attributes:
        table: One row per included subject, columns :data:`LABEL_COLUMNS`.
        excluded_other_pathology: Subjects in the archive with another pathology.
        excluded_not_in_archive: Neurotypical or spina bifida subjects listed in the participants
            table that have no folder in the archive (no image).
        repaired_sidecars: Sidecar files that needed the trailing-comma repair.
    """

    table: pd.DataFrame
    excluded_other_pathology: list[str] = field(default_factory=list)
    excluded_not_in_archive: list[str] = field(default_factory=list)
    repaired_sidecars: list[str] = field(default_factory=list)


def read_labels(path: Path) -> pd.DataFrame:
    """Read ``labels.csv`` with empty cells kept as empty strings and typed columns converted.

    Args:
        path: The labels file written by ``prepare_labels.py``.

    Returns:
        The table with ``label`` as int, ``gestational_age_weeks`` and ``srr_quality`` as float
        (an empty rating becomes NaN), ``ga_conflict`` as bool, and every other column as text
        where an empty cell is ``""`` (never NaN).

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If a column of :data:`LABEL_COLUMNS` is missing or a ``ga_conflict`` cell is
            neither ``True`` nor ``False``.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Labels file not found: {path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in LABEL_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    flags = frame["ga_conflict"].tolist()
    invalid = sorted({f for f in flags if f not in ("True", "False")})
    if invalid:
        raise ValueError(f"{path}: ga_conflict must be True or False, got {invalid}")
    frame["label"] = [int(v) for v in frame["label"]]
    frame["gestational_age_weeks"] = [float(v) for v in frame["gestational_age_weeks"]]
    frame["srr_quality"] = [float(v) if v else math.nan for v in frame["srr_quality"]]
    frame["ga_conflict"] = [f == "True" for f in flags]
    return frame


def resolve_path(raw_dir: Path, relative: str) -> Path:
    """Turn an ``image_path`` or ``seg_path`` of labels.csv into a file path.

    Args:
        raw_dir: The ``paths.raw_dir`` of the config on this machine.
        relative: A POSIX path relative to ``raw_dir``.

    Returns:
        The path on this machine.
    """
    return raw_dir.joinpath(*PurePosixPath(relative).parts)


def find_dataset_dir(raw_dir: Path) -> Path:
    """Find the BIDS dataset folder (the one with a ``participants.tsv``) inside ``raw_dir``.

    Args:
        raw_dir: The folder the archive was extracted into.

    Returns:
        The dataset folder, for example ``data/raw/feta_2.4``.

    Raises:
        FileNotFoundError: If ``raw_dir`` has no such folder.
        ValueError: If it has more than one.
    """
    found = sorted(p.parent for p in raw_dir.glob("*/participants.tsv"))
    if not found:
        raise FileNotFoundError(f"No dataset folder with a participants.tsv in {raw_dir}")
    if len(found) > 1:
        raise ValueError(f"More than one dataset folder in {raw_dir}: {[p.name for p in found]}")
    return found[0]


def build_labels(
    participants: pd.DataFrame,
    dataset_dir: Path,
    raw_dir: Path,
    archive_ga: pd.DataFrame | None,
    overrides: pd.DataFrame | None = None,
) -> LabelsResult:
    """Build the labels table.

    A subject is included if it is neurotypical or spina bifida and has a folder in the archive.
    A subject with a folder must have its image and segmentation: a missing file is an error, not a
    silent drop.

    Args:
        participants: Output of :func:`read_participants` for the extended table.
        dataset_dir: The BIDS dataset folder inside ``raw_dir``.
        raw_dir: The folder ``image_path`` and ``seg_path`` are relative to.
        archive_ga: Output of :func:`read_participants` for the archive's own table, used to flag a
            gestational age that differs between the two tables; None skips the comparison.
        overrides: Output of :func:`read_overrides`, applied after the table is built (the
            ``ga_conflict`` flag keeps describing the two source tables); None applies nothing.

    Returns:
        The table and the lists of excluded and repaired items.

    Raises:
        ValueError: If a subject appears twice, has an unknown ``Pathology`` value, or a sidecar is
            unreadable, if nothing is left, or an override is invalid (see :func:`apply_overrides`).
        FileNotFoundError: If an included subject lacks its image or segmentation.
    """
    if participants["participant_id"].duplicated().any():
        duplicated = participants.loc[participants["participant_id"].duplicated(), "participant_id"]
        raise ValueError(f"Duplicate participant ids: {sorted(duplicated)}")
    unknown = set(participants["pathology"]) - {"Pathological", *LABEL_NAMES}
    if unknown:
        raise ValueError(f"Unknown Pathology values: {sorted(unknown)}")
    archive = {} if archive_ga is None else archive_ga.set_index("participant_id")
    archive_values = {} if archive_ga is None else archive["gestational_age_weeks"].to_dict()

    result = LabelsResult(table=pd.DataFrame(columns=pd.Index(LABEL_COLUMNS)))
    rows: list[dict[str, object]] = []
    for person in participants.sort_values("participant_id").to_dict("records"):
        subject = str(person["participant_id"])
        in_archive = (dataset_dir / subject).is_dir()
        if person["pathology"] not in LABEL_NAMES:
            if in_archive:
                result.excluded_other_pathology.append(subject)
            continue
        if not in_archive:
            result.excluded_not_in_archive.append(subject)
            continue
        image, seg = _find_files(dataset_dir, subject)
        sidecar = read_sidecar(image.with_name(image.name.removesuffix(".nii.gz") + ".json"))
        if sidecar.repaired:
            result.repaired_sidecars.append(subject)
        label_name = LABEL_NAMES[str(person["pathology"])]
        ga = float(person["gestational_age_weeks"])
        rows.append(
            {
                "subject_id": subject,
                "label": LABEL_CODES[str(person["pathology"])],
                "label_name": label_name,
                "gestational_age_weeks": ga,
                "ga_conflict": subject in archive_values and archive_values[subject] != ga,
                "srr_quality": float(person["srr_quality"]),
                "recon_method": recon_method(image.name),
                "manufacturer": str(sidecar.data.get("Manufacturer", "")),
                "pathology_detail": str(person["free_text"]),
                "surgery_status": surgery_status(label_name, str(person["free_text"])),
                "image_path": image.relative_to(raw_dir).as_posix(),
                "seg_path": seg.relative_to(raw_dir).as_posix(),
                "qc_flag": OBLIQUE_FLAG if is_oblique(_affine(image)) else "",
            }
        )
    if not rows:
        raise ValueError(f"No neurotypical or spina bifida subject with images in {dataset_dir}")
    result.table = pd.DataFrame(rows, columns=pd.Index(LABEL_COLUMNS))
    if overrides is not None:
        result.table = apply_overrides(result.table, overrides)
    logger.info(
        "labels: %d included, %d other pathology excluded, %d without images excluded",
        len(rows),
        len(result.excluded_other_pathology),
        len(result.excluded_not_in_archive),
    )
    return result


def _find_files(dataset_dir: Path, subject: str) -> tuple[Path, Path]:
    """Return the T2w image and segmentation of a subject, which must both exist exactly once."""
    found: list[Path] = []
    for suffix in ("T2w", "dseg"):
        matches = sorted((dataset_dir / subject / "anat").glob(f"{subject}_rec-*_{suffix}.nii.gz"))
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected one {suffix} file for {subject} in {dataset_dir / subject / 'anat'}, "
                f"found {len(matches)}"
            )
        found.append(matches[0])
    return found[0], found[1]


def _affine(image: Path) -> npt.NDArray[np.floating]:
    """Read the affine from a NIfTI header without loading the data."""
    return nib.load(image).affine  # pyright: ignore[reportAttributeAccessIssue]
