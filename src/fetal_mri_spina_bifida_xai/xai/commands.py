"""The ``fmri ablate`` and ``fmri explain`` subcommands."""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from ..config import Config
from ..data.cache import preprocess_all, records_from_labels
from ..data.labels import read_labels
from ..evaluation.confounders import dilate_or_bbox_mask, sensitivity_checks, stratified_auc
from .attribution import summarize_attributions

# Cross-validates one model: config, arguments, model name, cache folder, run name.
TrainOne = Callable[[Config, argparse.Namespace, str, Path, str], None]

# Labels columns that the confounder checks need next to the predictions.
CHECK_COLUMNS = [
    "subject_id",
    "recon_method",
    "gestational_age_weeks",
    "surgery_status",
    "qc_flag",
    "ga_conflict",
]


def ablate(config: Config, args: argparse.Namespace, train_one: TrainOne) -> int:
    """Retrain the fine-tuned ResNet on images cut with a looser mask than the segmentation.

    Args:
        config: The configuration.
        args: Parsed arguments with ``mask`` and the training options.
        train_one: Cross-validates one model.

    Returns:
        The exit code.
    """
    paths = config.paths
    processed_dir = paths.processed_dir / args.mask
    report = preprocess_all(
        records_from_labels(read_labels(paths.labels_csv), paths.raw_dir),
        processed_dir,
        config.preprocessing,
        lambda mask: dilate_or_bbox_mask(mask, args.mask),
    )
    if report.failed:
        print(f"preprocessing failed: {report.failed}", file=sys.stderr)
        return 1
    train_one(config, args, "resnet18_ft", processed_dir, f"resnet18_ft_{args.mask}")
    return 0


def _check_confounders(config: Config, predictions: pd.DataFrame) -> None:
    """Write the stratified AUCs and the sensitivity checks of every model."""
    labels = read_labels(config.paths.labels_csv)
    merged = predictions.merge(labels[CHECK_COLUMNS], on="subject_id")
    parts = {
        str(name): pd.DataFrame(merged[merged["model"] == name])
        for name in merged["model"].unique()
    }
    strata = [
        stratified_auc(part, column).assign(model=model, column=column)
        for model, part in parts.items()
        for column in ("recon_method", "gestational_age_weeks", "surgery_status")
    ]
    checks = [sensitivity_checks(part).assign(model=model) for model, part in parts.items()]
    out_dir = config.paths.reports_dir / "xai"
    pd.concat(strata).to_csv(out_dir / "confounders.csv", index=False)
    pd.concat(checks).to_csv(out_dir / "sensitivity.csv", index=False)


def explain(config: Config, args: argparse.Namespace) -> int:
    """Explain the trained models and check the predictions for confounders.

    Args:
        config: The configuration.
        args: Parsed arguments with ``model`` and ``device``.

    Returns:
        The exit code.

    Raises:
        FileNotFoundError: If no model was trained or ``fmri evaluate`` has not run.
    """
    from ..models.trainer import pick_device
    from .explain import run_explain

    models_dir = config.paths.reports_dir / "models"
    runs = [
        file.stem.removeprefix("predictions_")
        for file in sorted(models_dir.glob("predictions_*.csv"))
    ]
    if args.model:
        runs = [run for run in runs if run == args.model]
    if not runs:
        raise FileNotFoundError(f"No trained model in {models_dir}; run `fmri train` first")
    # Read first: heatmaps take minutes, a missing file should fail before them.
    predictions = pd.read_csv(config.paths.reports_dir / "evaluation" / "predictions.csv")
    shares = pd.read_csv(run_explain(config, runs, pick_device(args.device)))
    for _, part in shares.groupby(["model", "method"]):
        print(f"== {part['model'].iloc[0]}, {part['method'].iloc[0]}")
        print(summarize_attributions(part).round(3).to_string())
    _check_confounders(config, predictions)
    return 0


def add_xai_commands(
    sub: "argparse._SubParsersAction[argparse.ArgumentParser]",
    common: argparse.ArgumentParser,
    training: argparse.ArgumentParser,
    device: argparse.ArgumentParser,
    train_one: TrainOne,
) -> None:
    """Register ``ablate`` and ``explain``.

    Args:
        sub: The subparsers of ``fmri``.
        common: Options of every command.
        training: Options of the training commands.
        device: The ``--device`` option.
        train_one: Cross-validates one model.
    """
    step = sub.add_parser("ablate", parents=[common, training, device], help="mask ablation")
    step.add_argument("--mask", choices=["bbox", "dilated"], default="bbox")
    step.set_defaults(handler=lambda config, args: ablate(config, args, train_one))
    step = sub.add_parser("explain", parents=[common, device], help="heatmaps and confounders")
    step.add_argument("--model", help="one run, for example resnet18_ft_bbox; default: all")
    step.set_defaults(handler=explain)
