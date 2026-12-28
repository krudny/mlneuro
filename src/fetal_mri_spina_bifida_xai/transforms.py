"""MONAI transform factories for the cached, masked and z-scored volumes."""

import math
from collections.abc import Callable
from typing import Any

# MONAI's package-level exports are not visible to pyright, so import from the defining modules.
from monai.transforms.compose import Compose
from monai.transforms.intensity.dictionary import (
    RandGaussianNoised,
    RandScaleIntensityd,
    RandShiftIntensityd,
)
from monai.transforms.spatial.dictionary import RandAffined, RandFlipd
from monai.transforms.utility.dictionary import EnsureTyped

# A dictionary transform as the dataset uses it: an item in, an item out.
ItemTransform = Callable[[dict[str, Any]], dict[str, Any]]

# Augmentation strengths from the plan: rotation up to 10 degrees, scale 0.9-1.1.
MAX_ROTATION_RAD = math.radians(10)
SCALE_RANGE = 0.1
# The volumes are z-scored, so the intensity jitter is in units of the brain's standard deviation.
NOISE_STD = 0.05
INTENSITY_SCALE = 0.1
INTENSITY_SHIFT = 0.1
# Axis 0 of a cached volume is left-right: the cache is stored in RAS orientation.
LEFT_RIGHT_AXIS = 0


def train_transforms(seed: int) -> ItemTransform:
    """Random augmentation of ``{"image": Tensor[1, D, H, W], ...}`` items.

    Small random affine (rotation up to 10 degrees, scale 0.9-1.1, zero padding), left-right flip,
    Gaussian noise and random intensity scale and shift. The shift also moves the background, which
    is accepted: it is a small, label-independent jitter.

    Args:
        seed: Seed of every random draw; the same seed gives the same sequence of augmentations.

    Returns:
        A dictionary transform acting on the ``image`` key and returning plain tensors.
    """
    pipeline = Compose(
        [
            RandAffined(
                keys=["image"],
                prob=1.0,
                rotate_range=(MAX_ROTATION_RAD,) * 3,
                scale_range=(SCALE_RANGE,) * 3,
                mode="bilinear",
                padding_mode="zeros",
            ),
            RandFlipd(keys=["image"], prob=0.5, spatial_axis=LEFT_RIGHT_AXIS),
            RandGaussianNoised(keys=["image"], prob=0.5, mean=0.0, std=NOISE_STD),
            RandScaleIntensityd(keys=["image"], factors=INTENSITY_SCALE, prob=0.5),
            RandShiftIntensityd(keys=["image"], offsets=INTENSITY_SHIFT, prob=0.5),
            EnsureTyped(keys=["image"], data_type="tensor", track_meta=False),
        ]
    )
    pipeline.set_random_state(seed=seed)
    return _as_item_transform(pipeline)


def eval_transforms() -> ItemTransform:
    """Transform for validation and test items: the image unchanged, as a plain tensor.

    Returns:
        A dictionary transform acting on the ``image`` key.
    """
    pipeline = Compose([EnsureTyped(keys=["image"], data_type="tensor", track_meta=False)])
    return _as_item_transform(pipeline)


def _as_item_transform(pipeline: Any) -> ItemTransform:
    """View a MONAI ``Compose`` as an item-to-item callable (its own annotations are wider)."""
    return pipeline
