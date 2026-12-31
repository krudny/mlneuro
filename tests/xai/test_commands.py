"""``fmri ablate`` and ``fmri explain`` on the synthetic workspace."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fetal_mri_spina_bifida_xai.cli import main
from fetal_mri_spina_bifida_xai.config import load_config

# Short CPU runs without downloading weights.
FAST = ["--epochs", "1", "--no-pretrained", "--device", "cpu"]
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class TestAblateAndExplain:
    @pytest.mark.slow
    def test_both_masks_are_trained_and_explained(self, prepared: Path) -> None:
        paths = load_config(prepared).paths
        config = ["--config", str(prepared)]

        assert main(["train", "--model", "attention_resnet18", *FAST, *config]) == 0
        assert main(["ablate", *FAST, *config]) == 0
        assert main(["evaluate", *config]) == 0
        assert main(["explain", "--device", "cpu", *config]) == 0

        xai = paths.reports_dir / "xai"
        shares = pd.read_csv(xai / "tissue_shares.csv")
        # Nine subjects per run; the attention model also has its attention maps.
        assert shares.groupby(["model", "method"]).size().to_dict() == {
            ("attention_resnet18", "attention"): 9,
            ("attention_resnet18", "gradcam"): 9,
            ("resnet18_ft_bbox", "gradcam"): 9,
        }
        assert (xai / "tissue_shares.png").read_bytes().startswith(PNG_SIGNATURE)
        assert list(xai.glob("attention_resnet18_attention_*.png"))
        assert (xai / "confounders.csv").is_file()
        assert (xai / "sensitivity.csv").is_file()
        # The synthetic blob is a box, so its bounding box is the same mask.
        cached = sorted(paths.processed_dir.glob("*_mask.npy"))
        boxed = sorted((paths.processed_dir / "bbox").glob("*_mask.npy"))
        assert [int(np.load(f).sum()) for f in boxed] == [int(np.load(f).sum()) for f in cached]

    def test_explain_needs_a_trained_model(
        self, prepared: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["explain", "--config", str(prepared)]) == 1

        assert "No trained model in" in capsys.readouterr().err
