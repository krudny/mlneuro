"""Tests for the augmentation and evaluation transform factories."""

from typing import Any

import pytest
import torch

from fetal_mri_spina_bifida_xai.transforms import eval_transforms, train_transforms

# Shape of the synthetic volumes; small so that the affine runs in milliseconds on a CPU.
SHAPE = (1, 16, 16, 16)


def _item(seed: int = 0) -> dict[str, Any]:
    generator = torch.Generator().manual_seed(seed)
    return {
        "image": torch.randn(SHAPE, generator=generator),
        "label": torch.tensor(1),
        "subject_id": "sub-001",
        "ga": 27.0,
    }


class TestTrainTransforms:
    # ------------------ determinism ----------------

    def test_the_same_seed_gives_the_same_augmented_volume(self) -> None:
        first = train_transforms(seed=7)(_item())
        second = train_transforms(seed=7)(_item())

        assert torch.equal(first["image"], second["image"])

    def test_another_seed_gives_a_different_volume(self) -> None:
        first = train_transforms(seed=7)(_item())
        second = train_transforms(seed=8)(_item())

        assert not torch.equal(first["image"], second["image"])

    # ------------------ output ----------------

    def test_the_output_is_a_plain_float32_tensor_of_the_input_shape(self) -> None:
        out = train_transforms(seed=0)(_item())

        assert type(out["image"]) is torch.Tensor
        assert out["image"].shape == SHAPE
        assert out["image"].dtype == torch.float32

    def test_the_other_keys_of_the_item_pass_through_unchanged(self) -> None:
        out = train_transforms(seed=0)(_item())

        assert (out["label"].item(), out["subject_id"], out["ga"]) == (1, "sub-001", 27.0)

    def test_the_volume_is_changed_by_the_augmentation(self) -> None:
        out = train_transforms(seed=0)(_item())

        assert not torch.equal(out["image"], _item()["image"])


class TestEvalTransforms:
    # ------------------ identity ----------------

    def test_the_image_is_returned_unchanged_as_a_plain_tensor(self) -> None:
        item = _item()

        out = eval_transforms()(item)

        assert type(out["image"]) is torch.Tensor
        assert torch.equal(out["image"], item["image"])
        assert out["image"].dtype == torch.float32


@pytest.mark.parametrize("seed", [0, 1])
def test_a_train_transform_is_reusable_for_many_items(seed: int) -> None:
    pipeline = train_transforms(seed=seed)

    shapes = [tuple(pipeline(_item(i))["image"].shape) for i in range(3)]

    assert shapes == [SHAPE] * 3
