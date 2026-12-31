"""Tests for the ``fmri`` command line, each subcommand end to end on the synthetic archive."""

import runpy
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

from fetal_mri_spina_bifida_xai.cli import main
from fetal_mri_spina_bifida_xai.config import load_config
from fetal_mri_spina_bifida_xai.data.labels import read_labels

from .conftest import truncate_file, write_scan

# The first eight bytes of every PNG file.
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _run(workspace: Path, *command: str) -> int:
    return main([*command, "--config", str(workspace)])


class TestPrepareLabels:
    # ------------------ labels.csv ----------------

    def test_it_writes_the_labels_of_the_included_subjects_and_reports_the_exclusions(
        self, workspace: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code = _run(workspace, "prepare-labels")

        labels = read_labels(tmp_path / "out" / "labels.csv")
        assert code == 0
        assert labels["subject_id"].tolist() == [
            "sub-001",
            "sub-002",
            "sub-003",
            "sub-005",
            "sub-006",
            "sub-007",
            "sub-011",
            "sub-012",
            "sub-013",
        ]
        report = capsys.readouterr().out
        assert "wrote 9 subjects" in report
        assert "excluded, other pathology (1): ['sub-004']" in report
        assert "excluded, no images in the archive (2): ['sub-009', 'sub-010']" in report
        assert "gestational age conflicts: ['sub-003']" in report
        assert "qc flags: [['sub-007', 'oblique_affine']]" in report

    def test_a_missing_archive_gives_exit_code_1_and_names_the_problem(
        self, workspace: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        (tmp_path / "raw" / "feta_test" / "participants.tsv").unlink()

        code = _run(workspace, "prepare-labels")

        assert code == 1
        assert "error: No dataset folder with a participants.tsv in" in capsys.readouterr().err


class TestPreprocess:
    # ------------------ cache ----------------

    def test_it_fills_the_cache_and_a_second_run_skips_everything(
        self, workspace: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _run(workspace, "prepare-labels")
        capsys.readouterr()

        first = _run(workspace, "preprocess")
        first_report = capsys.readouterr().out
        second = _run(workspace, "preprocess")

        assert (first, second) == (0, 0)
        assert "processed 9, skipped 0, failed 0" in first_report
        assert "processed 0, skipped 9, failed 0" in capsys.readouterr().out
        assert len(list((tmp_path / "processed").iterdir())) == 27

    def test_a_missing_image_gives_exit_code_1_and_is_named_in_the_report(
        self, workspace: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _run(workspace, "prepare-labels")
        image = tmp_path / "raw" / "feta_test" / "sub-001" / "anat" / "sub-001_rec-mial_T2w.nii.gz"
        image.unlink()

        code = _run(workspace, "preprocess")

        assert code == 1
        assert (
            f"FAILED sub-001_rec-mial_T2w: Image file not found: {image}" in capsys.readouterr().out
        )

    def test_a_truncated_image_gives_exit_code_1_and_the_other_volumes_are_cached(
        self, workspace: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _run(workspace, "prepare-labels")
        image = tmp_path / "raw" / "feta_test" / "sub-001" / "anat" / "sub-001_rec-mial_T2w.nii.gz"
        truncate_file(image)

        code = _run(workspace, "preprocess")

        output = capsys.readouterr().out
        cached = sorted(p.name for p in (tmp_path / "processed").glob("*_image.npy"))
        assert code == 1
        assert "processed 8, skipped 0, failed 1" in output
        assert f"FAILED sub-001_rec-mial_T2w: Cannot read {image} as a NIfTI image" in output
        assert len(cached) == 8
        assert "sub-001_rec-mial_T2w_image.npy" not in cached

    def test_without_labels_it_gives_exit_code_1(
        self, workspace: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code = _run(workspace, "preprocess")

        assert code == 1
        assert "error: Labels file not found:" in capsys.readouterr().err


class TestQc:
    # ------------------ montages ----------------

    def test_it_writes_one_png_per_class(self, workspace: Path, tmp_path: Path) -> None:
        _run(workspace, "prepare-labels")
        _run(workspace, "preprocess")

        code = main(["qc", "--config", str(workspace), "--per-class", "2"])

        assert code == 0
        montages = {
            name: (tmp_path / "reports" / "qc" / name).read_bytes()[:8]
            for name in ("neurotypical.png", "spina_bifida.png")
        }
        assert montages == {"neurotypical.png": PNG_SIGNATURE, "spina_bifida.png": PNG_SIGNATURE}


class TestFolds:
    # ------------------ folds.csv ----------------

    def test_it_writes_one_row_per_subject_and_repeat(
        self, workspace: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _run(workspace, "prepare-labels")

        code = _run(workspace, "folds")

        folds = pd.read_csv(tmp_path / "out" / "folds.csv")
        assert code == 0
        assert list(folds.columns) == ["subject_id", "repeat", "fold"]
        assert len(folds) == 9 * 2
        assert "wrote 18 rows (2 repeats)" in capsys.readouterr().out

    def test_folds_with_very_different_mean_ages_are_flagged_in_the_report(
        self, workspace: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _run(workspace, "prepare-labels")
        labels_csv = tmp_path / "out" / "labels.csv"
        labels = read_labels(labels_csv)
        # Ages from 20 to 35 weeks: with two folds of 4-5 subjects no split can keep both fold
        # means within a week of the overall mean.
        labels["gestational_age_weeks"] = [20.0, 35.0, 21.0, 34.0, 22.0, 33.0, 23.0, 32.0, 24.0]
        labels.to_csv(labels_csv, index=False)
        capsys.readouterr()

        code = _run(workspace, "folds")

        assert code == 0
        assert "WARNING: mean gestational age of folds" in capsys.readouterr().out

    def test_without_labels_it_gives_exit_code_1(self, workspace: Path) -> None:
        assert _run(workspace, "folds") == 1


class TestFeatures:
    # ------------------ features.csv ----------------

    def test_it_writes_the_volumes_and_a_plot(
        self, workspace: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _run(workspace, "prepare-labels")

        code = _run(workspace, "features")

        features = pd.read_csv(tmp_path / "out" / "features.csv")
        assert code == 0
        assert len(features) == 9
        assert features["vol_mm3_wm"].round(3).tolist() == [1536.0] * 9
        assert (tmp_path / "reports" / "seg_features_by_class.png").read_bytes()[
            :8
        ] == PNG_SIGNATURE
        assert "wrote 9 rows" in capsys.readouterr().out


class TestAll:
    # ------------------ the whole chain ----------------

    def test_every_step_runs_in_order_and_leaves_its_output(
        self, workspace: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code = _run(workspace, "all")

        steps = [line for line in capsys.readouterr().out.splitlines() if line.startswith("== ")]
        assert code == 0
        assert steps == ["== prepare-labels", "== preprocess", "== qc", "== folds", "== features"]
        outputs = [
            tmp_path / "out" / "labels.csv",
            tmp_path / "out" / "folds.csv",
            tmp_path / "out" / "features.csv",
            tmp_path / "reports" / "qc" / "neurotypical.png",
        ]
        assert [path.is_file() for path in outputs] == [True] * 4

    def test_it_stops_at_the_first_failing_step(
        self, workspace: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        (
            tmp_path / "raw" / "feta_test" / "sub-001" / "anat" / "sub-001_rec-mial_dseg.nii.gz"
        ).unlink()

        code = _run(workspace, "all")

        assert code == 1
        assert not (tmp_path / "out" / "folds.csv").exists()
        assert "error: Expected one dseg file for sub-001" in capsys.readouterr().err

    def test_a_step_that_reports_failure_without_raising_stops_the_chain(
        self, workspace: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        anat = tmp_path / "raw" / "feta_test" / "sub-001" / "anat"
        (tmp_path / "elsewhere").mkdir()
        other = write_scan(tmp_path / "elsewhere", "other", shape=(30, 20, 16))
        shutil.copy(
            other.image, anat / "sub-001_rec-mial_T2w.nii.gz"
        )  # image no longer fits its dseg

        code = _run(workspace, "all")

        assert code == 1
        assert not (tmp_path / "out" / "folds.csv").exists()
        assert "preprocess failed" in capsys.readouterr().err


class TestEntryPoints:
    # ------------------ usage ----------------

    def test_a_missing_config_file_gives_exit_code_1(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        missing = tmp_path / "nope.yaml"

        code = main(["folds", "--config", str(missing)])

        assert code == 1
        assert f"error: Config file not found: {missing}" in capsys.readouterr().err

    def test_a_missing_subcommand_is_a_usage_error(self) -> None:
        with pytest.raises(SystemExit) as raised:
            main([])

        assert raised.value.code == 2

    def test_the_module_can_be_run_with_python_dash_m(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        missing = tmp_path / "nope.yaml"
        monkeypatch.setattr(sys, "argv", ["fmri", "folds", "--config", str(missing)])

        with pytest.raises(SystemExit) as raised:
            runpy.run_module("fetal_mri_spina_bifida_xai", run_name="__main__")

        assert raised.value.code == 1


# Short CPU runs without downloading weights.
FAST = ["--epochs", "1", "--no-pretrained", "--device", "cpu"]


class TestModelCommands:
    @pytest.mark.slow
    def test_train_covers_all_four_models_and_evaluate_compares_them(self, prepared: Path) -> None:
        reports = load_config(prepared).paths.reports_dir

        assert _run(prepared, "train", *FAST) == 0
        assert _run(prepared, "evaluate") == 0

        summary = pd.read_csv(reports / "evaluation" / "summary.csv")
        assert sorted(summary["model"].unique()) == [
            "attention_resnet18",
            "ga_only",
            "ga_srr_recon",
            "recon_only",
            "resnet18",
            "resnet18_ft",
            "small_cnn",
            "srr_only",
            "tissue_volumes",
        ]

    @pytest.mark.slow
    def test_one_model_can_be_trained_over_all_repeats(self, prepared: Path) -> None:
        reports = load_config(prepared).paths.reports_dir

        assert _run(prepared, "train", "--model", "small_cnn", "--all-repeats", *FAST) == 0

        predictions = pd.read_csv(reports / "models" / "predictions_small_cnn.csv")
        assert sorted(predictions["repeat"].unique()) == [0, 1]

    def test_evaluate_scores_the_baselines_without_any_model(self, prepared: Path) -> None:
        assert _run(prepared, "evaluate") == 0

        summary = pd.read_csv(load_config(prepared).paths.reports_dir / "evaluation/summary.csv")
        assert len(summary["model"].unique()) == 5
