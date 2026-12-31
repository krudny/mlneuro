"""Fold training on the synthetic workspace."""

from pathlib import Path

import pandas as pd
import pytest
import torch

from fetal_mri_spina_bifida_xai.config import Config
from fetal_mri_spina_bifida_xai.data.labels import read_labels
from fetal_mri_spina_bifida_xai.models.trainer import (
    PREDICTION_COLUMNS,
    TrainSettings,
    pick_device,
    run_cv_training,
    weights_path,
)

# Two epochs without a download; patience 0 stops at the first epoch that does not improve.
SETTINGS = TrainSettings(epochs=3, patience=0, pretrained=False)


def _run(config: Config, out_dir: Path, settings: TrainSettings = SETTINGS) -> pd.DataFrame:
    return run_cv_training(
        read_labels(config.paths.labels_csv),
        pd.read_csv(config.paths.folds_csv),
        config.paths.processed_dir,
        out_dir,
        config.preprocessing,
        "small_cnn",
        settings,
        seed=config.seed,
        repeats=[0],
        device=torch.device("cpu"),
    )


class TestRunCvTraining:
    @pytest.mark.slow
    def test_every_subject_is_predicted_once_by_a_saved_model(
        self, prepared_config: Config, tmp_path: Path
    ) -> None:
        out_dir = tmp_path / "models"

        predictions = _run(prepared_config, out_dir)

        labels = read_labels(prepared_config.paths.labels_csv)
        assert list(predictions.columns) == PREDICTION_COLUMNS
        assert sorted(predictions["subject_id"]) == sorted(labels["subject_id"])
        assert sorted(p.name for p in out_dir.iterdir()) == [
            "predictions_small_cnn.csv",
            "small_cnn_r0_f0.pt",
            "small_cnn_r0_f1.pt",
        ]

    @pytest.mark.slow
    def test_the_same_seed_gives_the_same_predictions(
        self, prepared_config: Config, tmp_path: Path
    ) -> None:
        first = _run(prepared_config, tmp_path / "a")

        second = _run(prepared_config, tmp_path / "b")

        pd.testing.assert_frame_equal(first, second)


class TestPickDevice:
    def test_a_named_device_is_used_as_is(self) -> None:
        assert pick_device("cpu") == torch.device("cpu")

    def test_auto_picks_an_available_device(self) -> None:
        assert pick_device().type in {"cpu", "mps", "cuda"}


class TestWeightsPath:
    def test_run_repeat_and_fold_are_in_the_name(self, tmp_path: Path) -> None:
        assert weights_path(tmp_path, "resnet18", 1, 3) == tmp_path / "resnet18_r1_f3.pt"
