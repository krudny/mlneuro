"""Tests for the augmentation and evaluation transform factories."""

import pickle
from pathlib import Path

import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from fetal_mri_spina_bifida_xai.data.dataset import FetalMRIDataset, Item
from fetal_mri_spina_bifida_xai.data.transforms import eval_transforms, train_transforms

from ..conftest import SYNTHETIC_PREPROCESSING, make_labels_table
from .conftest import write_cache

# Shape of the synthetic volumes; small so that the affine runs in milliseconds on a CPU.
SHAPE = (1, 16, 16, 16)


def _item(seed: int = 0) -> Item:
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

    def test_repeated_calls_for_the_same_subject_draw_new_augmentations(self) -> None:
        pipeline = train_transforms(seed=7)

        first = pipeline(_item())
        second = pipeline(_item())

        assert not torch.equal(first["image"], second["image"])

    def test_a_pickled_copy_gives_the_same_output_as_the_original(self) -> None:
        pipeline = train_transforms(seed=7)
        copy = pickle.loads(pickle.dumps(pipeline))

        assert torch.equal(pipeline(_item())["image"], copy(_item())["image"])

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


@pytest.mark.slow  # starts worker processes, a few seconds each
class TestTrainTransformsInWorkers:
    # ------------------ DataLoader with worker processes ----------------

    @staticmethod
    def _outputs(tmp_path: Path, seed: int, generator_seed: int) -> list[torch.Tensor]:
        """Run one epoch over four copies of the same subject with two worker processes."""
        labels = make_labels_table({(0, "mial"): 1})
        write_cache(tmp_path, labels)
        dataset = FetalMRIDataset(
            pd.concat([labels] * 4, ignore_index=True),
            tmp_path,
            transform=train_transforms(seed),
            preprocessing=SYNTHETIC_PREPROCESSING,
        )
        loader = DataLoader(
            dataset,
            batch_size=1,
            num_workers=2,
            generator=torch.Generator().manual_seed(generator_seed),
        )
        return [batch["image"] for batch in loader]

    def test_the_same_image_at_two_positions_is_not_augmented_identically(
        self, tmp_path: Path
    ) -> None:
        outputs = self._outputs(tmp_path, seed=7, generator_seed=1)

        # Positions 0 and 1 are handled by different workers.
        assert not torch.equal(outputs[0], outputs[1])

    def test_two_runs_with_the_same_seeds_give_identical_outputs(self, tmp_path: Path) -> None:
        first = self._outputs(tmp_path / "a", seed=7, generator_seed=1)
        second = self._outputs(tmp_path / "b", seed=7, generator_seed=1)

        assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))

    def test_another_loader_seed_gives_other_augmentations(self, tmp_path: Path) -> None:
        first = self._outputs(tmp_path / "a", seed=7, generator_seed=1)
        second = self._outputs(tmp_path / "b", seed=7, generator_seed=2)

        assert not torch.equal(first[0], second[0])
