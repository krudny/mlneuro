"""The four classifiers: shapes, frozen layers and that they can learn."""

import re

import pytest
import torch
from torch import nn

from fetal_mri_spina_bifida_xai.models.nets import (
    MODEL_NAMES,
    AttentionResNet,
    FineTunedResNet,
    SpatialAttention3D,
    build_model,
    cam_layer,
    make_resnet18_backbone,
)

from .conftest import losses_while_fitting


class TestBuildModel:
    @pytest.mark.parametrize("name", MODEL_NAMES)
    def test_a_batch_gives_one_logit_per_sample(self, name: str) -> None:
        logits = build_model(name, pretrained=False)(torch.zeros(2, 1, 32, 32, 32))

        assert logits.shape == (2, 1)

    def test_an_unknown_name_is_rejected(self) -> None:
        with pytest.raises(ValueError, match=re.escape("Unknown model 'vgg'")):
            build_model("vgg", pretrained=False)

    @pytest.mark.slow
    @pytest.mark.parametrize("name", MODEL_NAMES)
    def test_overfitting_eight_samples_lowers_the_loss(self, name: str) -> None:
        torch.manual_seed(0)

        losses = losses_while_fitting(build_model(name, pretrained=False), steps=15)

        assert losses[-1] < losses[0] / 2


class TestFineTunedResNet:
    @pytest.mark.parametrize("model_class", [FineTunedResNet, AttentionResNet])
    def test_only_layer4_and_what_follows_it_is_trainable(
        self, model_class: type[FineTunedResNet]
    ) -> None:
        model = model_class(make_resnet18_backbone(pretrained=False))

        trainable = {n.split(".")[0] for n, p in model.named_parameters() if p.requires_grad}

        expected = {"layer4", "fc"} | ({"attention"} if model_class is AttentionResNet else set())
        assert trainable == expected

    def test_frozen_batch_norms_stay_in_evaluation_mode(self) -> None:
        model = FineTunedResNet(make_resnet18_backbone(pretrained=False))

        model.train()

        assert (model.bn1.training, model.layer3.training, model.layer4.training) == (
            False,
            False,
            True,
        )


class TestAttention:
    def test_the_maps_are_weighted_by_the_attention(self) -> None:
        block = SpatialAttention3D(channels=3)
        with torch.no_grad():
            for parameter in block.conv.parameters():
                parameter.zero_()  # sigmoid(0) = 0.5 everywhere

        weighted, attention = block(torch.ones(1, 3, 2, 2, 2))

        assert torch.equal(attention, torch.full((1, 1, 2, 2, 2), 0.5))
        assert torch.equal(weighted, torch.full((1, 3, 2, 2, 2), 0.5))

    def test_the_model_returns_logits_and_attention(self) -> None:
        model = AttentionResNet(make_resnet18_backbone(pretrained=False))

        logits, attention = model.forward_with_attention(torch.zeros(2, 1, 32, 32, 32))

        # 32 voxels halved by the max pool and by layers 2, 3 and 4.
        assert (logits.shape, attention.shape) == ((2, 1), (2, 1, 2, 2, 2))


class TestCamLayer:
    @pytest.mark.parametrize(
        ("name", "attribute"), [("small_cnn", "features"), ("resnet18", "layer4")]
    )
    def test_the_last_convolutional_part_is_chosen(self, name: str, attribute: str) -> None:
        model = build_model(name, pretrained=False)

        assert cam_layer(model) is getattr(model, attribute)

    def test_an_unknown_model_is_rejected(self) -> None:
        with pytest.raises(ValueError, match=re.escape("No Grad-CAM layer known for Linear")):
            cam_layer(nn.Linear(1, 1))
