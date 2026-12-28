"""Tests for the shared table helper."""

import re

import pytest

from fetal_mri_spina_bifida_xai.data.tables import require_columns


class TestRequireColumns:
    # ------------------ check ----------------

    def test_a_table_with_every_required_column_passes(self) -> None:
        require_columns(["a", "b", "c"], ("b", "a"), "demo table")

    def test_the_missing_columns_are_listed_in_the_order_they_were_required(self) -> None:
        with pytest.raises(
            ValueError, match=re.escape("demo table is missing columns: ['z', 'y']")
        ):
            require_columns(["a", "b"], ("z", "a", "y"), "demo table")
