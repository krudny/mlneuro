import json
from pathlib import Path

import numpy as np
import pandas as pd

from fetal_mri_spina_bifida_xai.config import PreprocessingConfig
from fetal_mri_spina_bifida_xai.data.cache import cache_paths, config_fingerprint
from fetal_mri_spina_bifida_xai.data.labels import LABEL_COLUMNS, LabelsResult, build_labels
from fetal_mri_spina_bifida_xai.data.metadata import read_participants

from ..conftest import DATASET_NAME, SYNTHETIC_PREPROCESSING

# ------------------ expected labels ----------------


def scan_path(subject: str, recon: str, kind: str) -> str:
    return f"{DATASET_NAME}/{subject}/anat/{subject}_rec-{recon}_{kind}.nii.gz"


def label_row(
    subject: str,
    label: int,
    ga: float,
    conflict: bool,
    srr: float,
    recon: str,
    detail: str,
    surgery: str,
    qc: str = "",
) -> dict[str, object]:
    return {
        "subject_id": subject,
        "label": label,
        "label_name": "spina_bifida" if label else "neurotypical",
        "gestational_age_weeks": ga,
        "ga_conflict": conflict,
        "srr_quality": srr,
        "recon_method": recon,
        "manufacturer": "GE",
        "pathology_detail": detail,
        "surgery_status": surgery,
        "image_path": scan_path(subject, recon, "T2w"),
        "seg_path": scan_path(subject, recon, "dseg"),
        "qc_flag": qc,
    }


# What build_labels must return for the synthetic cohort in conftest.COHORT.
EXPECTED_LABELS = pd.DataFrame(
    [
        label_row("sub-001", 0, 28.0, False, 3.0, "mial", "", "none"),
        label_row("sub-002", 1, 25.5, False, 2.33, "mial", "SB postop with heterotopia", "post"),
        label_row("sub-003", 1, 24.9, True, 1.0, "irtk", "SB preop", "pre"),
        label_row("sub-005", 1, 26.0, False, 2.0, "mial", "SB", "unknown"),
        label_row("sub-006", 0, 30.1, False, 2.67, "irtk", "", "none"),
        label_row("sub-007", 1, 21.5, False, 1.67, "mial", "", "unknown", "oblique_affine"),
    ],
    columns=pd.Index(LABEL_COLUMNS),
)


def make_overrides(*rows: tuple[str, str, str]) -> pd.DataFrame:
    return pd.DataFrame(
        [[subject, field, value, "test"] for subject, field, value in rows],
        columns=pd.Index(["subject_id", "field", "value", "source"]),
    )


# ------------------ processed cache ----------------

# Shape of the synthetic cached volumes (the real cache is 128 x 128 x 128).
CACHE_SHAPE = (16, 16, 16)


def write_cache(
    processed_dir: Path,
    labels: pd.DataFrame,
    config: PreprocessingConfig = SYNTHETIC_PREPROCESSING,
) -> None:
    """Write a cache in the format of ``preprocess_to_cache`` for every row of a labels table.

    The cached image of ``sub-NNN`` is constant and equal to NNN (exact in float16 up to 2048), so
    a test can tell which subject a tensor came from; the mask is all ones. The meta file carries
    the fingerprint of ``config``.

    Args:
        processed_dir: Cache folder, created if missing.
        labels: A table from :func:`make_labels_table`.
        config: The settings the cache claims to have been built with.
    """
    processed_dir.mkdir(parents=True, exist_ok=True)
    for subject, path in zip(labels["subject_id"], labels["image_path"], strict=True):
        cached = cache_paths(processed_dir, path)
        value = float(subject.removeprefix("sub-"))
        np.save(cached.image, np.full(CACHE_SHAPE, value, dtype=np.float16))
        np.save(cached.mask, np.ones(CACHE_SHAPE, dtype=np.uint8))
        cached.meta.write_text(json.dumps({"fingerprint": config_fingerprint(config)}))


# ------------------ labels of the synthetic archive ----------------


def build_synthetic_labels(
    archive: tuple[Path, Path],
    *,
    participants: pd.DataFrame | None = None,
    archive_table: bool = False,
    overrides: pd.DataFrame | None = None,
) -> LabelsResult:
    """Run :func:`build_labels` on the synthetic archive of the ``archive`` fixture.

    Args:
        archive: The fixture's ``(raw_dir, extended participants table)``.
        participants: A participants frame to use instead of reading the extended table.
        archive_table: Also pass the archive's own table, so that age conflicts are flagged.
        overrides: Metadata overrides to apply.

    Returns:
        The labels result.
    """
    raw_dir, extended = archive
    dataset = raw_dir / DATASET_NAME
    return build_labels(
        read_participants(extended) if participants is None else participants,
        dataset,
        raw_dir,
        read_participants(dataset / "participants.tsv") if archive_table else None,
        overrides,
    )
