"""Tests for the cache-backed dataset and the fold helper."""

import re
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from fetal_mri_spina_bifida_xai.config import PreprocessingConfig
from fetal_mri_spina_bifida_xai.data.dataset import FetalMRIDataset, Item

from ..conftest import SYNTHETIC_PREPROCESSING, make_labels_table
from .conftest import CACHE_SHAPE, write_cache


class TestFetalMRIDataset:
    # ------------------ items ----------------

    def test_an_item_has_the_documented_keys_shapes_and_dtypes(self, tmp_path: Path) -> None:
        labels = make_labels_table({(0, "mial"): 2, (1, "irtk"): 2})
        write_cache(tmp_path, labels)

        item = FetalMRIDataset(labels, tmp_path, preprocessing=SYNTHETIC_PREPROCESSING)[0]

        assert sorted(item) == ["ga", "image", "label", "subject_id"]
        assert item["image"].shape == (1, *CACHE_SHAPE)
        assert item["image"].dtype == torch.float32
        assert item["label"].dtype == torch.long
        assert item["label"].shape == ()
        assert isinstance(item["subject_id"], str)
        assert isinstance(item["ga"], float)

    def test_an_item_carries_the_values_of_its_own_row(self, tmp_path: Path) -> None:
        labels = make_labels_table({(0, "mial"): 2, (1, "irtk"): 2})
        write_cache(tmp_path, labels)

        item = FetalMRIDataset(labels, tmp_path, preprocessing=SYNTHETIC_PREPROCESSING)[2]

        # The third row is sub-003, spina bifida; its cached image is filled with 3 and its age is
        # 21 + (3 * 3) % 14 = 30 weeks.
        assert item["subject_id"] == "sub-003"
        assert item["label"].item() == 1
        assert item["ga"] == 30.0
        assert torch.equal(item["image"], torch.full((1, *CACHE_SHAPE), 3.0))

    def test_the_dataset_has_one_item_per_row(self, tmp_path: Path) -> None:
        labels = make_labels_table({(0, "mial"): 3, (1, "irtk"): 2})
        write_cache(tmp_path, labels)

        assert len(FetalMRIDataset(labels, tmp_path, preprocessing=SYNTHETIC_PREPROCESSING)) == 5

    def test_a_transform_is_applied_to_the_item(self, tmp_path: Path) -> None:
        labels = make_labels_table({(0, "mial"): 1})
        write_cache(tmp_path, labels)

        def double(item: Item) -> Item:
            return {**item, "image": item["image"] * 2}

        item = FetalMRIDataset(
            labels, tmp_path, transform=double, preprocessing=SYNTHETIC_PREPROCESSING
        )[0]

        assert torch.equal(item["image"], torch.full((1, *CACHE_SHAPE), 2.0))

    def test_a_batch_of_four_goes_through_a_dataloader(self, tmp_path: Path) -> None:
        labels = make_labels_table({(0, "mial"): 2, (1, "irtk"): 2})
        write_cache(tmp_path, labels)

        batch = next(
            iter(
                DataLoader(
                    FetalMRIDataset(labels, tmp_path, preprocessing=SYNTHETIC_PREPROCESSING),
                    batch_size=4,
                )
            )
        )

        assert batch["image"].shape == (4, 1, *CACHE_SHAPE)
        assert batch["image"].dtype == torch.float32
        assert batch["label"].tolist() == [0, 0, 1, 1]
        assert batch["subject_id"] == ["sub-001", "sub-002", "sub-003", "sub-004"]

    # ------------------ stale cache ----------------

    def test_a_cache_built_with_the_configured_settings_is_accepted(self, tmp_path: Path) -> None:
        labels = make_labels_table({(0, "mial"): 2})
        write_cache(tmp_path, labels)

        dataset = FetalMRIDataset(labels, tmp_path, preprocessing=SYNTHETIC_PREPROCESSING)

        assert dataset[0]["image"].shape == (1, *CACHE_SHAPE)

    def test_a_cache_built_with_other_settings_is_rejected_at_construction(
        self, tmp_path: Path
    ) -> None:
        labels = make_labels_table({(0, "mial"): 1})
        write_cache(tmp_path, labels)
        other = PreprocessingConfig((1.0, 1.0, 1.0), (16, 16, 16), 4.0, (0.5, 99.5))

        with pytest.raises(
            ValueError,
            match=re.escape("Cache of sub-001_rec-mial_T2w was built with other preprocessing"),
        ):
            FetalMRIDataset(labels, tmp_path, preprocessing=other)

    def test_a_cache_without_metadata_is_rejected_when_settings_are_given(
        self, tmp_path: Path
    ) -> None:
        labels = make_labels_table({(0, "mial"): 1})
        write_cache(tmp_path, labels)
        (tmp_path / "sub-001_rec-mial_T2w_meta.json").unlink()

        with pytest.raises(ValueError, match=re.escape("(stored None, configured")):
            FetalMRIDataset(labels, tmp_path, preprocessing=SYNTHETIC_PREPROCESSING)

    @pytest.mark.parametrize(
        "content",
        [
            pytest.param(b"[]", id="json-list"),
            pytest.param(b"null", id="json-null"),
            pytest.param(b"\xff\xfe\x00\x80garbage", id="binary-garbage"),
        ],
    )
    def test_a_damaged_meta_file_is_rejected_with_the_advice_to_rerun_preprocess(
        self, tmp_path: Path, content: bytes
    ) -> None:
        labels = make_labels_table({(0, "mial"): 1})
        write_cache(tmp_path, labels)
        (tmp_path / "sub-001_rec-mial_T2w_meta.json").write_bytes(content)

        with pytest.raises(ValueError, match=re.escape("rerun `fmri preprocess`")):
            FetalMRIDataset(labels, tmp_path, preprocessing=SYNTHETIC_PREPROCESSING)

    def test_an_array_of_the_wrong_shape_is_rejected_when_it_is_loaded(
        self, tmp_path: Path
    ) -> None:
        labels = make_labels_table({(0, "mial"): 1})
        write_cache(tmp_path, labels)
        array = tmp_path / "sub-001_rec-mial_T2w_image.npy"
        np.save(array, np.zeros((8, 8, 8), dtype=np.float16))
        dataset = FetalMRIDataset(labels, tmp_path, preprocessing=SYNTHETIC_PREPROCESSING)

        with pytest.raises(
            ValueError,
            match=re.escape(f"Cached image {array} has shape (8, 8, 8), expected (16, 16, 16)"),
        ):
            dataset[0]

    # ------------------ errors ----------------

    def test_a_missing_cache_file_is_reported_by_name(self, tmp_path: Path) -> None:
        labels = make_labels_table({(0, "mial"): 2})
        write_cache(tmp_path, labels)
        (tmp_path / "sub-002_rec-mial_T2w_image.npy").unlink()

        with pytest.raises(
            FileNotFoundError,
            match=re.escape(
                f"Cached image not found: {tmp_path / 'sub-002_rec-mial_T2w_image.npy'} (1 missing)"
            ),
        ):
            FetalMRIDataset(labels, tmp_path, preprocessing=SYNTHETIC_PREPROCESSING)

    def test_a_missing_column_is_named(self, tmp_path: Path) -> None:
        labels = make_labels_table({(0, "mial"): 1}).drop(columns=["image_path"])

        with pytest.raises(
            ValueError, match=re.escape("labels table is missing columns: ['image_path']")
        ):
            FetalMRIDataset(labels, tmp_path, preprocessing=SYNTHETIC_PREPROCESSING)
