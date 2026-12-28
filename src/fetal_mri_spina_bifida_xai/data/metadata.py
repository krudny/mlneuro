"""Metadata of the participants: the participants table, sidecar JSON files and overrides.

The column names and values used here were read from the real files and are recorded in
``docs/data_notes.md``.
"""

import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

# Values of the ``Pathology`` column of the extended participants table.
SPINA_BIFIDA = "Spina Bifida"
NEUROTYPICAL = "Neurotypical"
LABEL_NAMES = {NEUROTYPICAL: "neurotypical", SPINA_BIFIDA: "spina_bifida"}
LABEL_CODES = {NEUROTYPICAL: 0, SPINA_BIFIDA: 1}
# Header of the free-text column: it has no name in the file (the header line ends with a tab).
FREE_TEXT = "free_text"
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
