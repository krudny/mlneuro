"""Heatmaps: 3D Grad-CAM and the spatial attention of AttentionResNet."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from ..models.nets import AttentionResNet


def _min_max(maps: Tensor) -> Tensor:
    """Scale every sample to [0, 1]; a constant map becomes zeros."""
    flat = maps.flatten(1)
    low = flat.min(dim=1).values.view(-1, 1, 1, 1, 1)
    span = flat.max(dim=1).values.view(-1, 1, 1, 1, 1) - low
    return (maps - low) / torch.where(span > 0, span, torch.ones_like(span))


def grad_cam(model: nn.Module, images: Tensor, layer: nn.Module) -> Tensor:
    """Grad-CAM of the predicted class.

    Args:
        model: Model with one logit per sample; it is put in evaluation mode.
        images: Batch ``(B, 1, D, H, W)``.
        layer: The convolutional layer to explain.

    Returns:
        Heatmaps ``(B, 1, d, h, w)`` in [0, 1], at the resolution of ``layer``.
    """
    model.eval()
    captured: list[Tensor] = []

    def keep(_module: nn.Module, _inputs: object, output: Tensor) -> None:
        captured.append(output)

    handle = layer.register_forward_hook(keep)
    try:
        with torch.enable_grad():
            logits = model(images.clone().requires_grad_(True)).flatten()
            # For a neurotypical prediction the evidence is what lowers the logit.
            sign = torch.where(logits.detach() > 0, 1.0, -1.0)
            gradients = torch.autograd.grad((sign * logits).sum(), captured[0])[0]
    finally:
        handle.remove()
    weights = gradients.mean(dim=(2, 3, 4), keepdim=True)
    cam = torch.relu((weights * captured[0].detach()).sum(dim=1, keepdim=True))
    return _min_max(cam)


def attention_map(model: AttentionResNet, images: Tensor) -> Tensor:
    """The spatial attention of a batch.

    Args:
        model: The attention model; it is put in evaluation mode.
        images: Batch ``(B, 1, D, H, W)``.

    Returns:
        Heatmaps ``(B, 1, d, h, w)`` in [0, 1].
    """
    model.eval()
    with torch.no_grad():
        return _min_max(model.forward_with_attention(images)[1])


def upsample_heatmap(heatmap: Tensor, size: Sequence[int]) -> Tensor:
    """Trilinear interpolation to the volume shape.

    Args:
        heatmap: ``(B, 1, d, h, w)``.
        size: Wanted ``(D, H, W)``.

    Returns:
        ``(B, 1, D, H, W)``.
    """
    return nn.functional.interpolate(heatmap, size=tuple(size), mode="trilinear")
