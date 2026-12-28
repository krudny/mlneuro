"""Tests for the package entry point."""

import pytest

from fetal_mri_spina_bifida_xai import main


class TestMain:
    # ------------------ main ----------------

    def test_the_placeholder_command_greets_by_the_project_name(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        main()

        assert capsys.readouterr().out == "Hello from fetal-mri-spina-bifida-xai!\n"
