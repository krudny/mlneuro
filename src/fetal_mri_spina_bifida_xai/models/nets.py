"""The four classifiers: a small CNN and three variants of a 3D ResNet-18."""

from typing import Self

import torch
from monai.networks.nets.resnet import ResNet, resnet18
from torch import Tensor, nn


def make_resnet18_backbone(pretrained: bool = True) -> ResNet:
    """Build a one-channel 3D ResNet-18 without its head.

    Args:
        pretrained: Load the MedicalNet weights (downloaded from Hugging Face on first use).

    Returns:
        The MONAI network.
    """
    return resnet18(
        pretrained=pretrained,
        spatial_dims=3,
        n_input_channels=1,
        feed_forward=False,
        shortcut_type="A",
        bias_downsample=True,
    )


class ResNetClassifier(nn.Module):
    """ResNet features, global average pooling and one output logit."""

    def __init__(self, backbone: ResNet) -> None:
        """Take the layers of a backbone and add the head.

        Args:
            backbone: Output of :func:`make_resnet18_backbone`.
        """
        super().__init__()
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.act = backbone.act
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Linear(512, 1)

    def features(self, x: Tensor) -> Tensor:
        """Run the convolutional part.

        Args:
            x: Batch of shape ``(B, 1, D, H, W)``.

        Returns:
            The output of ``layer4``.
        """
        x = self.maxpool(self.act(self.bn1(self.conv1(x))))
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))

    def head(self, x: Tensor) -> Tensor:
        """Turn feature maps into logits of shape ``(B, 1)``.

        Args:
            x: Feature maps of shape ``(B, 512, d, h, w)``.

        Returns:
            One logit per sample.
        """
        return self.fc(self.pool(x).flatten(1))

    def forward(self, x: Tensor) -> Tensor:
        """Classify a batch.

        Args:
            x: Batch of shape ``(B, 1, D, H, W)``.

        Returns:
            Logits of shape ``(B, 1)``; positive means spina bifida.
        """
        return self.head(self.features(x))


class FineTunedResNet(ResNetClassifier):
    """ResNet with everything frozen except ``layer4`` and the head."""

    def __init__(self, backbone: ResNet) -> None:
        """Freeze the early layers.

        Args:
            backbone: Output of :func:`make_resnet18_backbone`.
        """
        super().__init__(backbone)
        for module in self._frozen():
            module.requires_grad_(False)

    def _frozen(self) -> tuple[nn.Module, ...]:
        return (self.conv1, self.bn1, self.layer1, self.layer2, self.layer3)

    def train(self, mode: bool = True) -> Self:
        """Switch modes but keep the frozen batch norms in evaluation mode.

        Args:
            mode: True for training.

        Returns:
            The model.
        """
        super().train(mode)
        for module in self._frozen():
            module.eval()
        return self


class SpatialAttention3D(nn.Module):
    """One attention weight in (0, 1) per spatial position."""

    def __init__(self, channels: int = 512) -> None:
        """Build the 1x1x1 convolution.

        Args:
            channels: Channels of the incoming feature maps.
        """
        super().__init__()
        self.conv = nn.Conv3d(channels, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Weight the feature maps.

        Args:
            x: Feature maps ``(B, C, d, h, w)``.

        Returns:
            The weighted maps and the attention ``(B, 1, d, h, w)``.
        """
        attention = self.sigmoid(self.conv(x))
        return x * attention, attention


class AttentionResNet(FineTunedResNet):
    """:class:`FineTunedResNet` with spatial attention after ``layer4``."""

    def __init__(self, backbone: ResNet) -> None:
        """Add the attention block.

        Args:
            backbone: Output of :func:`make_resnet18_backbone`.
        """
        super().__init__(backbone)
        self.attention = SpatialAttention3D()

    def forward_with_attention(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Classify a batch and return where the model looked.

        Args:
            x: Batch of shape ``(B, 1, D, H, W)``.

        Returns:
            Logits ``(B, 1)`` and attention ``(B, 1, d, h, w)``.
        """
        weighted, attention = self.attention(self.features(x))
        return self.head(weighted), attention

    def forward(self, x: Tensor) -> Tensor:
        """Classify a batch.

        Args:
            x: Batch of shape ``(B, 1, D, H, W)``.

        Returns:
            Logits of shape ``(B, 1)``.
        """
        return self.forward_with_attention(x)[0]


def _block(channels_in: int, channels_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(channels_in, channels_out, kernel_size=3, padding=1),
        nn.BatchNorm3d(channels_out),
        nn.ReLU(),
        nn.MaxPool3d(2),
    )


class Small3DCNN(nn.Module):
    """Three convolution blocks trained from scratch."""

    def __init__(self) -> None:
        """Build the layers."""
        super().__init__()
        self.features = nn.Sequential(_block(1, 8), _block(8, 16), _block(16, 32))
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Classify a batch.

        Args:
            x: Batch of shape ``(B, 1, D, H, W)``.

        Returns:
            Logits of shape ``(B, 1)``.
        """
        return self.fc(self.pool(self.features(x)).flatten(1))


MODEL_NAMES = ("small_cnn", "resnet18", "resnet18_ft", "attention_resnet18")


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    """Create a model by name.

    Args:
        name: One of :data:`MODEL_NAMES`.
        pretrained: Load MedicalNet weights into the ResNet backbone.

    Returns:
        The model.

    Raises:
        ValueError: If the name is unknown.
    """
    if name == "small_cnn":
        return Small3DCNN()
    resnets = {
        "resnet18": ResNetClassifier,
        "resnet18_ft": FineTunedResNet,
        "attention_resnet18": AttentionResNet,
    }
    if name not in resnets:
        raise ValueError(f"Unknown model '{name}', expected one of {MODEL_NAMES}")
    return resnets[name](make_resnet18_backbone(pretrained))


def cam_layer(model: nn.Module) -> nn.Module:
    """Pick the layer Grad-CAM reads: the last convolutional one.

    Args:
        model: A model made by :func:`build_model`.

    Returns:
        ``layer4`` for a ResNet, the block stack of :class:`Small3DCNN`.

    Raises:
        ValueError: For any other model.
    """
    if isinstance(model, ResNetClassifier):
        return model.layer4
    if isinstance(model, Small3DCNN):
        return model.features
    raise ValueError(f"No Grad-CAM layer known for {type(model).__name__}")
