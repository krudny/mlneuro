"""Tests for loading and validating the YAML configuration."""

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from fetal_mri_spina_bifida_xai.config import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    Config,
    CVConfig,
    PathsConfig,
    PreprocessingConfig,
    load_config,
)


class TestLoadConfig:
    # ------------------ values ----------------

    def test_a_valid_file_becomes_the_matching_frozen_dataclass(
        self,
        write_config: Callable[[dict[str, Any]], Path],
        config_dict: dict[str, Any],
        tmp_path: Path,
    ) -> None:
        config = load_config(write_config(config_dict), root=tmp_path)

        assert config == Config(
            seed=7,
            paths=PathsConfig(
                raw_dir=tmp_path / "data/raw",
                participants_tsv=tmp_path / "data/participants.tsv",
                metadata_overrides=tmp_path / "configs/metadata_overrides.csv",
                processed_dir=tmp_path / "data/processed",
                labels_csv=tmp_path / "data/labels.csv",
                folds_csv=tmp_path / "data/folds.csv",
                features_csv=tmp_path / "data/features.csv",
                reports_dir=tmp_path / "reports",
            ),
            preprocessing=PreprocessingConfig(
                target_spacing_mm=(2.0, 2.0, 2.0),
                target_shape=(64, 64, 64),
                bbox_margin_mm=4.0,
                clip_percentiles=(1.0, 99.0),
            ),
            cv=CVConfig(n_folds=5, n_repeats=3),
        )

    def test_the_loaded_config_cannot_be_modified(
        self, write_config: Callable[[dict[str, Any]], Path], config_dict: dict[str, Any]
    ) -> None:
        config = load_config(write_config(config_dict))

        with pytest.raises(AttributeError, match="cannot assign to field 'seed'"):
            config.seed = 1  # pyright: ignore[reportAttributeAccessIssue]

    def test_relative_paths_default_to_the_repository_root(
        self, write_config: Callable[[dict[str, Any]], Path], config_dict: dict[str, Any]
    ) -> None:
        config = load_config(write_config(config_dict))

        assert config.paths.raw_dir == PROJECT_ROOT / "data/raw"

    def test_the_shipped_default_config_loads_with_the_global_seed_42(self) -> None:
        config = load_config(DEFAULT_CONFIG_PATH)

        assert config.seed == 42
        assert config.preprocessing.target_shape == (128, 128, 128)
        assert config.cv == CVConfig(n_folds=5, n_repeats=3)

    # ------------------ errors ----------------

    def test_a_missing_file_is_reported_by_path(self, tmp_path: Path) -> None:
        missing = tmp_path / "nope.yaml"

        with pytest.raises(FileNotFoundError, match=re.escape(f"Config file not found: {missing}")):
            load_config(missing)

    def test_a_missing_section_is_reported_by_name(
        self, write_config: Callable[[dict[str, Any]], Path], config_dict: dict[str, Any]
    ) -> None:
        del config_dict["cv"]

        with pytest.raises(
            ValueError, match=re.escape("Config section 'config' is missing keys: ['cv']")
        ):
            load_config(write_config(config_dict))

    def test_an_unknown_key_is_rejected_so_that_typos_do_not_pass_silently(
        self, write_config: Callable[[dict[str, Any]], Path], config_dict: dict[str, Any]
    ) -> None:
        config_dict["cv"]["n_fold"] = 5

        with pytest.raises(
            ValueError, match=re.escape("Config section 'cv' has unknown keys: ['n_fold']")
        ):
            load_config(write_config(config_dict))

    def test_a_section_that_is_not_a_mapping_is_rejected(
        self, write_config: Callable[[dict[str, Any]], Path], config_dict: dict[str, Any]
    ) -> None:
        config_dict["paths"] = ["data/raw"]

        with pytest.raises(ValueError, match=re.escape("Config section 'paths' must be a mapping")):
            load_config(write_config(config_dict))

    @pytest.mark.parametrize(
        ("section", "key", "value", "message"),
        [
            pytest.param(
                "preprocessing",
                "target_spacing_mm",
                [1.0, 1.0],
                "'target_spacing_mm' must be a list of 3 numbers",
                id="spacing-with-two-values",
            ),
            pytest.param(
                "preprocessing",
                "target_shape",
                [64, 64],
                "'target_shape' must be a list of 3 numbers",
                id="shape-with-two-values",
            ),
            pytest.param(
                "preprocessing",
                "clip_percentiles",
                [99.5],
                "'clip_percentiles' must be a list of 2 numbers",
                id="one-percentile",
            ),
            pytest.param(
                "preprocessing",
                "target_spacing_mm",
                [1.0, 0.0, 1.0],
                "target_spacing_mm must be positive",
                id="zero-spacing",
            ),
            pytest.param(
                "preprocessing",
                "target_shape",
                [64, -1, 64],
                "target_shape must be positive",
                id="negative-shape",
            ),
            pytest.param(
                "preprocessing",
                "bbox_margin_mm",
                -1.0,
                "bbox_margin_mm must not be negative",
                id="negative-margin",
            ),
            pytest.param(
                "preprocessing",
                "clip_percentiles",
                [99.0, 1.0],
                "clip_percentiles must satisfy 0 <= low < high <= 100",
                id="reversed-percentiles",
            ),
            pytest.param("cv", "n_folds", 1, "n_folds must be at least 2", id="single-fold"),
            pytest.param("cv", "n_repeats", 0, "n_repeats must be at least 1", id="no-repeats"),
        ],
    )
    def test_an_invalid_value_is_rejected_with_a_message_naming_it(
        self,
        write_config: Callable[[dict[str, Any]], Path],
        config_dict: dict[str, Any],
        section: str,
        key: str,
        value: Any,
        message: str,
    ) -> None:
        config_dict[section][key] = value

        with pytest.raises(ValueError, match=re.escape(message)):
            load_config(write_config(config_dict))

    @pytest.mark.parametrize(
        ("section", "key", "value", "message"),
        [
            pytest.param(None, "seed", True, "'seed' must be an integer, got True", id="bool-seed"),
            pytest.param(None, "seed", "42", "'seed' must be an integer, got '42'", id="text-seed"),
            pytest.param(
                "cv", "n_folds", "5", "'n_folds' must be an integer, got '5'", id="text-folds"
            ),
            pytest.param(
                "cv",
                "n_repeats",
                2.5,
                "'n_repeats' must be an integer, got 2.5",
                id="float-repeats",
            ),
            pytest.param(
                "preprocessing",
                "target_shape",
                [64, 64, 64.5],
                "'target_shape' must be an integer, got 64.5",
                id="float-shape",
            ),
        ],
    )
    def test_a_value_that_is_not_an_integer_is_rejected_even_if_it_converts(
        self,
        write_config: Callable[[dict[str, Any]], Path],
        config_dict: dict[str, Any],
        section: str | None,
        key: str,
        value: Any,
        message: str,
    ) -> None:
        target = config_dict if section is None else config_dict[section]
        target[key] = value

        with pytest.raises(ValueError, match=re.escape(message)):
            load_config(write_config(config_dict))
