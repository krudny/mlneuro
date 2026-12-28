"""Load ``configs/default.yaml`` into a frozen, validated dataclass."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# The repository root, three levels above this file (src/<package>/config.py).
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


@dataclass(frozen=True, slots=True)
class PathsConfig:
    """Locations of inputs and generated output, all absolute after loading."""

    raw_dir: Path
    participants_tsv: Path
    metadata_overrides: Path
    processed_dir: Path
    labels_csv: Path
    folds_csv: Path
    features_csv: Path
    reports_dir: Path


@dataclass(frozen=True, slots=True)
class PreprocessingConfig:
    """Settings of the preprocessing pipeline.

    Attributes:
        target_spacing_mm: Voxel size after resampling, in mm.
        target_shape: Output volume shape in voxels.
        bbox_margin_mm: Margin added around the brain bounding box, in mm.
        clip_percentiles: Lower and upper intensity percentile used for clipping.
    """

    target_spacing_mm: tuple[float, float, float]
    target_shape: tuple[int, int, int]
    bbox_margin_mm: float
    clip_percentiles: tuple[float, float]


@dataclass(frozen=True, slots=True)
class CVConfig:
    """Cross-validation settings: ``n_folds`` folds, repeated ``n_repeats`` times."""

    n_folds: int
    n_repeats: int


@dataclass(frozen=True, slots=True)
class Config:
    """The whole configuration."""

    seed: int
    paths: PathsConfig
    preprocessing: PreprocessingConfig
    cv: CVConfig


def load_config(path: Path = DEFAULT_CONFIG_PATH, root: Path | None = None) -> Config:
    """Read a YAML configuration file.

    Args:
        path: The YAML file to read.
        root: Directory that relative paths in the file are resolved against. Defaults to the
            repository root.

    Returns:
        The validated configuration, with every path absolute.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If a section or key is missing or unknown, or a value is invalid.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = PROJECT_ROOT if root is None else root

    top = _section(raw, "config", {"seed", "paths", "preprocessing", "cv"})
    paths = _section(top["paths"], "paths", set(PathsConfig.__dataclass_fields__))
    prep = _section(
        top["preprocessing"], "preprocessing", set(PreprocessingConfig.__dataclass_fields__)
    )
    cv = _section(top["cv"], "cv", set(CVConfig.__dataclass_fields__))

    config = Config(
        seed=_int(top["seed"], "seed"),
        paths=PathsConfig(**{key: base / str(value) for key, value in paths.items()}),
        preprocessing=PreprocessingConfig(
            target_spacing_mm=_float_triple(prep["target_spacing_mm"], "target_spacing_mm"),
            target_shape=_int_triple(prep["target_shape"], "target_shape"),
            bbox_margin_mm=float(prep["bbox_margin_mm"]),
            clip_percentiles=_pair(prep["clip_percentiles"], "clip_percentiles"),
        ),
        cv=CVConfig(
            n_folds=_int(cv["n_folds"], "n_folds"), n_repeats=_int(cv["n_repeats"], "n_repeats")
        ),
    )
    _validate(config)
    return config


def _section(value: Any, name: str, expected: set[str]) -> dict[str, Any]:
    """Check that ``value`` is a mapping with exactly the ``expected`` keys."""
    if not isinstance(value, dict):
        raise ValueError(f"Config section '{name}' must be a mapping")
    missing = expected - value.keys()
    if missing:
        raise ValueError(f"Config section '{name}' is missing keys: {sorted(missing)}")
    unknown = value.keys() - expected
    if unknown:
        raise ValueError(f"Config section '{name}' has unknown keys: {sorted(unknown)}")
    return value


def _int(value: Any, name: str) -> int:
    """Return ``value`` if it is an integer; ``bool`` and strings are not."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"'{name}' must be an integer, got {value!r}")
    return value


def _int_triple(value: Any, name: str) -> tuple[int, int, int]:
    """Convert a three-element list of integers to a tuple."""
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"'{name}' must be a list of 3 numbers")
    a, b, c = (_int(item, name) for item in value)
    return a, b, c


def _float_triple(value: Any, name: str) -> tuple[float, float, float]:
    """Convert a three-element list to a tuple of floats."""
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"'{name}' must be a list of 3 numbers")
    a, b, c = (float(item) for item in value)
    return a, b, c


def _pair(value: Any, name: str) -> tuple[float, float]:
    """Convert a two-element list to a tuple of floats."""
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"'{name}' must be a list of 2 numbers")
    return float(value[0]), float(value[1])


def _validate(config: Config) -> None:
    """Reject values that no pipeline could work with."""
    prep = config.preprocessing
    if any(s <= 0 for s in prep.target_spacing_mm):
        raise ValueError("target_spacing_mm must be positive")
    if any(n <= 0 for n in prep.target_shape):
        raise ValueError("target_shape must be positive")
    if prep.bbox_margin_mm < 0:
        raise ValueError("bbox_margin_mm must not be negative")
    low, high = prep.clip_percentiles
    if not 0 <= low < high <= 100:
        raise ValueError("clip_percentiles must satisfy 0 <= low < high <= 100")
    if config.cv.n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    if config.cv.n_repeats < 1:
        raise ValueError("n_repeats must be at least 1")
