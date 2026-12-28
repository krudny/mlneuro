"""MONAI transform factories for the cached, masked and z-scored volumes."""

import hashlib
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
from torch.utils.data import get_worker_info

# A dictionary transform as the dataset uses it: an item in, an item out.
ItemTransform = Callable[[dict[str, Any]], dict[str, Any]]

# Head pose is not aligned in the cache: the principal axes of the 62 brain masks are tilted from
# the array axes by 17 degrees on average (90th percentile 29, maximum 43; measured on the cached
# masks), in both reconstruction methods. The plan's 10 degrees would cover only a part of that
# spread, so rotations go up to 30 degrees. No alignment step is applied.
MAX_ROTATION_DEG = 30
MAX_ROTATION_RAD = math.radians(MAX_ROTATION_DEG)
# Scale 0.9-1.1 as in the plan.
SCALE_RANGE = 0.1
# The volumes are z-scored, so the intensity jitter is in units of the brain's standard deviation.
NOISE_STD = 0.05
INTENSITY_SCALE = 0.1
INTENSITY_SHIFT = 0.1
# Axis 0 of a cached volume is left-right: the cache is stored in RAS orientation.
LEFT_RIGHT_AXIS = 0


class TrainTransform:
    """Random augmentation of ``{"image": Tensor[1, D, H, W], ...}`` items.

    Small random affine (zero padding), left-right flip, Gaussian noise and random intensity scale
    and shift. The intensity shift also moves the background, which is accepted: it is a small,
    label-independent jitter.

    The random state is re-derived for every call from ``(seed, subject_id, base, n)``, where
    ``n`` counts the earlier calls for that subject in this process and ``base`` is the seed PyTorch
    gives the current DataLoader worker (0 outside a worker). Workers therefore never repeat each
    other's draws (a plain ``Compose`` would be copied with the same state into every worker), the
    draws change from epoch to epoch (PyTorch draws a new base seed per epoch), and a run is
    reproducible when the DataLoader gets a seeded ``generator``.
    """

    def __init__(self, seed: int) -> None:
        """Build the pipeline.

        Args:
            seed: Seed that every random draw is derived from.
        """
        self._seed = seed
        self._calls: dict[str, int] = {}
        self._pipeline = Compose(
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

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        """Augment one item.

        Args:
            item: A dataset item with ``image`` and ``subject_id``.

        Returns:
            The item with an augmented, plain-tensor ``image``.
        """
        subject = str(item["subject_id"])
        count = self._calls.get(subject, 0)
        self._calls[subject] = count + 1
        worker = get_worker_info()
        base = 0 if worker is None else worker.seed
        digest = hashlib.sha256(f"{self._seed}|{subject}|{base}|{count}".encode()).digest()
        self._pipeline.set_random_state(seed=int.from_bytes(digest[:4], "big"))
        return _as_item(self._pipeline(item))


def train_transforms(seed: int) -> ItemTransform:
    """Create the training augmentation (see :class:`TrainTransform`).

    Args:
        seed: Seed that every random draw is derived from.

    Returns:
        A picklable dictionary transform acting on the ``image`` key.
    """
    return TrainTransform(seed)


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


def _as_item(result: Any) -> dict[str, Any]:
    """View the result of a MONAI ``Compose`` call as the item dictionary it is."""
    return result
