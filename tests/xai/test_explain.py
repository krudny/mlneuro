"""Explaining trained runs."""

import re

import pytest
import torch

from fetal_mri_spina_bifida_xai.config import Config
from fetal_mri_spina_bifida_xai.xai.explain import explain_run, outcome


class TestOutcome:
    @pytest.mark.parametrize(
        ("label", "prob", "expected"),
        [(1, 0.5, "TP"), (0, 0.2, "TN"), (0, 0.9, "FP"), (1, 0.4, "FN")],
    )
    def test_cell_of_the_confusion_matrix(self, label: int, prob: float, expected: str) -> None:
        assert outcome(label, prob) == expected


class TestExplainRun:
    def test_an_unknown_run_is_rejected(self, prepared_config: Config) -> None:
        with pytest.raises(ValueError, match=re.escape("Unknown run 'vgg'")):
            explain_run(prepared_config, "vgg", torch.device("cpu"))

    def test_a_run_without_repeat_0_is_rejected(self, prepared_config: Config) -> None:
        models_dir = prepared_config.paths.reports_dir / "models"
        models_dir.mkdir(parents=True)
        (models_dir / "predictions_small_cnn.csv").write_text(
            "subject_id,repeat,fold,label,prob\nsub-001,1,0,0,0.5\n"
        )

        with pytest.raises(ValueError, match=re.escape("has no predictions for repeat 0")):
            explain_run(prepared_config, "small_cnn", torch.device("cpu"))
