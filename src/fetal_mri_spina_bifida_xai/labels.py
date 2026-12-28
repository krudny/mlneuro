"""Build the ``labels.csv`` table from the FeTA archive and the extended participants table.

The diagnosis comes from ``data/participants.tsv`` (the extended table with spina bifida); the
archive's own ``participants.tsv`` is only compared against it for gestational age. The column names
and label values used here were read from the real files and are recorded in ``docs/data_notes.md``.
"""

import csv
import json
import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import nibabel as nib
import numpy as np
import numpy.typing as npt
import pandas as pd

logger = logging.getLogger(__name__)

# Values of the ``Pathology`` column of the extended participants table.
SPINA_BIFIDA = "Spina Bifida"
NEUROTYPICAL = "Neurotypical"

LABEL_NAMES = {NEUROTYPICAL: "neurotypical", SPINA_BIFIDA: "spina_bifida"}
LABEL_CODES = {NEUROTYPICAL: 0, SPINA_BIFIDA: 1}

# Header of the free-text column: it has no name in the file (the header line ends with a tab).
FREE_TEXT = "free_text"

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

# Fields that configs/metadata_overrides.csv may change, and the values allowed for surgery_status.
OVERRIDABLE_FIELDS = ("gestational_age_weeks", "surgery_status", "manufacturer")
SURGERY_STATUSES = ("none", "pre", "post", "unknown")
OVERRIDE_COLUMNS = ["subject_id", "field", "value", "source"]

_REQUIRED_COLUMNS = ("participant_id", "Pathology", "Gestational age")
_RECON_PATTERN = re.compile(r"_rec-(mial|irtk)_")
_TRAILING_COMMA = re.compile(r",(\s*[}\]])")


@dataclass(frozen=True)
class Sidecar:
    """A BIDS sidecar JSON file.

    Attributes:
        data: The parsed content; empty if the file does not exist.
        repaired: True if the file was not valid JSON and a trailing comma had to be removed.
    """

    data: dict[str, object]
    repaired: bool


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


def read_participants(path: Path) -> pd.DataFrame:
    """Read a ``participants.tsv`` by column name.

    The extended table has a fifth column with no name (its header line ends with a tab) that holds
    free-text remarks; it is returned as ``free_text``. The archive's own table lacks the optional
    columns, which come back empty.

    Args:
        path: The tab-separated file.

    Returns:
        A frame with ``participant_id``, ``pathology``, ``gestational_age_weeks`` (float),
        ``srr_quality`` (float, NaN if the column is absent) and ``free_text`` (empty string if
        absent).

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If a required column is missing or a row has more fields than the header.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Participants table not found: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.reader(handle, delimiter="\t") if any(row)]
    if not rows:
        raise ValueError(f"{path} is empty")
    header = [name.strip() for name in rows[0]]
    if header[-1] == "":
        header[-1] = FREE_TEXT
    missing = [name for name in _REQUIRED_COLUMNS if name not in header]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    records: list[dict[str, str]] = []
    for number, row in enumerate(rows[1:], start=2):
        if len(row) > len(header):
            raise ValueError(
                f"{path} line {number} has {len(row)} fields, header has {len(header)}"
            )
        padded = row + [""] * (len(header) - len(row))
        records.append(dict(zip(header, (cell.strip() for cell in padded), strict=True)))
    return pd.DataFrame(
        {
            "participant_id": [r["participant_id"] for r in records],
            "pathology": [r["Pathology"] for r in records],
            "gestational_age_weeks": [float(r["Gestational age"]) for r in records],
            "srr_quality": [float(r.get("SRR quality rating") or "nan") for r in records],
            "free_text": [r.get(FREE_TEXT, "") for r in records],
        }
    )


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


def surgery_status(label_name: str, free_text: str) -> str:
    """Map a subject's class and free-text remark to a surgery status.

    Only what the remark states is used: ``SB postop...`` is post-operative, ``SB preop...`` is
    pre-operative, and any other spina bifida subject (including a bare ``SB``) stays unknown.

    Args:
        label_name: ``neurotypical`` or ``spina_bifida``.
        free_text: The remark from the participants table, possibly empty.

    Returns:
        ``none``, ``pre``, ``post`` or ``unknown``.
    """
    if label_name == LABEL_NAMES[NEUROTYPICAL]:
        return "none"
    if free_text.startswith("SB postop"):
        return "post"
    if free_text.startswith("SB preop"):
        return "pre"
    return "unknown"


def recon_method(image_name: str) -> str:
    """Read the reconstruction method from a BIDS file name.

    Args:
        image_name: For example ``sub-001_rec-mial_T2w.nii.gz``.

    Returns:
        ``mial`` or ``irtk``.

    Raises:
        ValueError: If the name has no ``rec-mial`` or ``rec-irtk`` entity.
    """
    match = _RECON_PATTERN.search(image_name)
    if match is None:
        raise ValueError(f"Cannot read the reconstruction method from file name: {image_name}")
    return match.group(1)


def is_oblique(affine: npt.NDArray[np.floating], tolerance_deg: float = 1.0) -> bool:
    """Tell whether a voxel axis is tilted away from every anatomical axis.

    Flips and axis swaps are not oblique; only a rotation is.

    Args:
        affine: 4x4 voxel-to-world matrix.
        tolerance_deg: Largest accepted angle between a voxel axis and its nearest world axis.

    Returns:
        True if any voxel axis is tilted by more than ``tolerance_deg``.
    """
    columns = np.asarray(affine, dtype=float)[:3, :3]
    unit = columns / np.linalg.norm(columns, axis=0)
    # The largest component of a unit vector is the cosine of its angle to the nearest axis.
    angles = np.degrees(np.arccos(np.clip(np.abs(unit).max(axis=0), -1.0, 1.0)))
    return bool((angles > tolerance_deg).any())


def read_sidecar(path: Path) -> Sidecar:
    """Read a BIDS sidecar JSON, tolerating the trailing commas found in the FeTA files.

    Args:
        path: The ``.json`` file; a missing file gives an empty result.

    Returns:
        The parsed content and whether a repair was needed. The file itself is never changed.

    Raises:
        ValueError: If the content is not JSON even without trailing commas.
    """
    if not path.is_file():
        return Sidecar(data={}, repaired=False)
    text = path.read_text(encoding="utf-8")
    try:
        return Sidecar(data=json.loads(text), repaired=False)
    except json.JSONDecodeError:
        pass
    try:
        return Sidecar(data=json.loads(_TRAILING_COMMA.sub(r"\1", text)), repaired=True)
    except json.JSONDecodeError as error:
        raise ValueError(f"Sidecar {path} is not valid JSON: {error}") from error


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


def read_overrides(path: Path) -> pd.DataFrame:
    """Read the metadata overrides file.

    Lines starting with ``#`` are comments, so an example can be kept in the file.

    Args:
        path: CSV with the columns ``subject_id, field, value, source``.

    Returns:
        The overrides as strings, possibly with no rows.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the columns are not exactly :data:`OVERRIDE_COLUMNS`.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Metadata overrides file not found: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.reader(handle) if row and not row[0].startswith("#")]
    if not rows or [name.strip() for name in rows[0]] != OVERRIDE_COLUMNS:
        raise ValueError(f"{path} must start with the header {','.join(OVERRIDE_COLUMNS)}")
    return pd.DataFrame(
        [[cell.strip() for cell in row] for row in rows[1:]], columns=pd.Index(OVERRIDE_COLUMNS)
    )


def apply_overrides(table: pd.DataFrame, overrides: pd.DataFrame) -> pd.DataFrame:
    """Replace single values of the labels table with the ones of the overrides file.

    Args:
        table: A labels table.
        overrides: Output of :func:`read_overrides`.

    Returns:
        A copy of ``table`` with the overrides applied, in file order.

    Raises:
        ValueError: If a field is not overridable, a subject is not in the table, a
            ``surgery_status`` value is invalid, a gestational age is not a number, or the same
            subject and field appear twice.
    """
    result = table.copy()
    duplicated = overrides.duplicated(["subject_id", "field"])
    if duplicated.any():
        pairs = overrides.loc[duplicated, ["subject_id", "field"]].values.tolist()
        raise ValueError(f"Duplicate overrides for (subject, field): {pairs}")
    for row in overrides.to_dict("records"):
        subject, name, value = str(row["subject_id"]), str(row["field"]), str(row["value"])
        if name not in OVERRIDABLE_FIELDS:
            raise ValueError(f"Cannot override field '{name}'; allowed: {list(OVERRIDABLE_FIELDS)}")
        position = result.index[(result["subject_id"] == subject).to_numpy()]
        if len(position) == 0:
            raise ValueError(f"Override for {subject} but it is not in the labels table")
        if name == "surgery_status" and value not in SURGERY_STATUSES:
            raise ValueError(
                f"Invalid surgery_status '{value}' for {subject}; allowed: {list(SURGERY_STATUSES)}"
            )
        if name == "gestational_age_weeks":
            try:
                result.loc[position, name] = float(value)
            except ValueError:
                raise ValueError(
                    f"Gestational age '{value}' for {subject} is not a number"
                ) from None
        else:
            result.loc[position, name] = value
    return result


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
