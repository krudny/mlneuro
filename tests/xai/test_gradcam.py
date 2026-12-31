"""Grad-CAM, attention maps and upsampling on volumes small enough to work out by hand."""

import pytest
import torch

from fetal_mri_spina_bifida_xai.xai.gradcam import attention_map, grad_cam, upsample_heatmap

from .conftest import EchoAttention, TwoChannelModel

# One row of four voxels.
IMAGE = torch.tensor([0.0, 1.0, 2.0, 4.0]).view(1, 1, 1, 1, 4)


class TestGradCam:
    @pytest.mark.parametrize(
        "channel",
        [pytest.param(0, id="positive-logit"), pytest.param(1, id="negated-negative-logit")],
    )
    def test_the_heatmap_follows_the_evidence_for_the_predicted_class(self, channel: int) -> None:
        model = TwoChannelModel(channel)

        heatmap = grad_cam(model, IMAGE, model.conv)

        assert heatmap.flatten().tolist() == pytest.approx([0.0, 0.25, 0.5, 1.0])

    def test_no_evidence_gives_an_empty_map(self) -> None:
        model = TwoChannelModel(0)

        heatmap = grad_cam(model, torch.zeros(2, 1, 1, 1, 4), model.conv)

        assert torch.equal(heatmap, torch.zeros(2, 1, 1, 1, 4))


class TestAttentionMap:
    def test_each_sample_is_scaled_to_the_unit_range(self) -> None:
        images = torch.cat([IMAGE + 3, torch.full_like(IMAGE, 7.0)])

        heatmap = attention_map(EchoAttention(), images)

        assert heatmap.flatten().tolist() == pytest.approx([0.0, 0.25, 0.5, 1.0, 0, 0, 0, 0])


class TestUpsampleHeatmap:
    def test_values_are_interpolated_between_voxel_centres(self) -> None:
        heatmap = torch.tensor([0.0, 1.0]).view(1, 1, 1, 1, 2)

        result = upsample_heatmap(heatmap, (1, 1, 4))

        assert result.shape == (1, 1, 1, 1, 4)
        assert result.flatten().tolist() == pytest.approx([0.0, 0.25, 0.75, 1.0])
