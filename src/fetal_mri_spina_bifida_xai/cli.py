"""The ``fmri`` command: every step of the Part 1 pipeline as a subcommand.

``fmri all`` runs them in order: ``prepare-labels``, ``preprocess``, ``qc``, ``folds``,
``features``. ``train``, ``evaluate``, ``ablate`` and ``explain`` build on their output.
Every subcommand reads its settings from the YAML config (``--config``), prints a
short report and returns 0, or returns 1 after printing the reason to stderr when an input is
missing or invalid.
"""

import argparse
import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DEFAULT_CONFIG_PATH, Config, load_config
from .data.cache import cache_paths, preprocess_all, records_from_labels
from .data.features import compute_features
from .data.labels import build_labels, find_dataset_dir, read_labels
from .data.metadata import read_overrides, read_participants
from .data.splits import fold_summary, make_folds
from .evaluation.baselines import cv_predictions
from .evaluation.metrics import feature_baseline_predictions, summarize_fold_metrics
from .viz import save_boxplots_by_class, save_qc_montage
from .xai.commands import add_xai_commands

DESCRIPTION = "Fetal MRI spina bifida pipeline: data, training, evaluation, explanations."

# One subcommand: it gets the configuration and the parsed arguments, and returns the exit code.
Command = Callable[[Config, argparse.Namespace], int]

# The columns plotted by `fmri features`, and the ones summarised in its report.
FEATURE_PLOT_COLUMNS = [
    "vol_mm3_lv",
    "vol_mm3_cbm",
    "ratio_lv_cbm",
    "frac_lv",
    "gestational_age_weeks",
]
FEATURE_SUMMARY_COLUMNS = ["vol_mm3_lv", "vol_mm3_cbm", "ratio_lv_cbm", "gestational_age_weeks"]

# The same names as models.nets.MODEL_NAMES; importing that would load torch for every command.
MODEL_CHOICES = ["small_cnn", "resnet18", "resnet18_ft", "attention_resnet18"]
# Predictors of the baselines that never see the brain.
CONFOUNDER_BASELINES = {
    "ga_only": ["gestational_age_weeks"],
    "srr_only": ["srr_quality"],
    "recon_only": ["recon_method"],
    "ga_srr_recon": ["gestational_age_weeks", "srr_quality", "recon_method"],
}


def _write_csv(table: pd.DataFrame, path: Path) -> None:
    """Write a table without its index, creating the folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)


def prepare_labels(config: Config, _args: argparse.Namespace) -> int:
    """Write labels.csv from the archive and the participants tables and report the exclusions."""
    paths = config.paths
    dataset_dir = find_dataset_dir(paths.raw_dir)
    result = build_labels(
        read_participants(paths.participants_tsv),
        dataset_dir,
        paths.raw_dir,
        read_participants(dataset_dir / "participants.tsv"),
        read_overrides(paths.metadata_overrides),
    )
    table = result.table
    _write_csv(table, paths.labels_csv)

    print(f"wrote {len(table)} subjects to {paths.labels_csv}")
    print(table["label_name"].value_counts().to_string())
    print(
        f"excluded, other pathology ({len(result.excluded_other_pathology)}): "
        f"{result.excluded_other_pathology}"
    )
    print(
        f"excluded, no images in the archive ({len(result.excluded_not_in_archive)}): "
        f"{result.excluded_not_in_archive}"
    )
    print(f"sidecars repaired (trailing commas): {len(result.repaired_sidecars)}")
    print(f"gestational age conflicts: {table.loc[table['ga_conflict'], 'subject_id'].tolist()}")
    flagged = table.loc[table["qc_flag"] != "", ["subject_id", "qc_flag"]]
    print(f"qc flags: {flagged.values.tolist()}")
    return 0


def preprocess(config: Config, _args: argparse.Namespace) -> int:
    """Fill the preprocessing cache; return 1 if a volume failed."""
    labels = read_labels(config.paths.labels_csv)
    report = preprocess_all(
        records_from_labels(labels, config.paths.raw_dir),
        config.paths.processed_dir,
        config.preprocessing,
    )
    print(
        f"processed {len(report.processed)}, skipped {len(report.skipped)}, "
        f"failed {len(report.failed)}"
    )
    for key, message in report.failed.items():
        print(f"  FAILED {key}: {message}")
    return 1 if report.failed else 0


def qc(config: Config, args: argparse.Namespace) -> int:
    """Write one QC montage per class: a seeded sample of subjects, three views, mask outlined."""
    labels = read_labels(config.paths.labels_csv)
    rng = np.random.default_rng(config.seed)
    for name, group in labels.groupby("label_name"):
        count = min(args.per_class, len(group))
        chosen = group.iloc[np.sort(rng.choice(len(group), count, replace=False))]
        items = []
        for row in chosen.itertuples():
            cached = cache_paths(config.paths.processed_dir, str(row.image_path))
            title = f"{row.subject_id} {row.recon_method} GA {row.gestational_age_weeks}"
            items.append((title, np.load(cached.image).astype(np.float32), np.load(cached.mask)))
        save_qc_montage(items, config.paths.reports_dir / "qc" / f"{name}.png")
    return 0


def folds(config: Config, _args: argparse.Namespace) -> int:
    """Write folds.csv and print the per-fold table of the first repetition."""
    labels = read_labels(config.paths.labels_csv)
    table = make_folds(labels, config.cv.n_folds, config.cv.n_repeats, config.seed)
    _write_csv(table, config.paths.folds_csv)

    summary = fold_summary(labels, table, repeat=0)
    print(f"wrote {len(table)} rows ({config.cv.n_repeats} repeats) to {config.paths.folds_csv}")
    print(summary.round(2).to_string(index=False))
    if bool(summary["ga_flag"].any()):
        flagged = sorted(int(f) for f in summary.loc[summary["ga_flag"], "fold"].unique())
        print(f"WARNING: mean gestational age of folds {flagged} is far from the overall mean")
    return 0


def features(config: Config, _args: argparse.Namespace) -> int:
    """Write features.csv (tissue volumes) and a box plot per class."""
    labels = read_labels(config.paths.labels_csv)
    table = compute_features(labels, config.paths.raw_dir)
    _write_csv(table, config.paths.features_csv)

    merged = table.merge(labels, on="subject_id")
    save_boxplots_by_class(
        merged,
        FEATURE_PLOT_COLUMNS,
        "label_name",
        config.paths.reports_dir / "seg_features_by_class.png",
    )
    print(f"wrote {len(table)} rows to {config.paths.features_csv}")
    summary = merged.groupby("label_name")[FEATURE_SUMMARY_COLUMNS].agg(["mean", "std"])
    print(summary.round(2).to_string())
    return 0


# The steps of `fmri all`, in the order they depend on each other.
PIPELINE: dict[str, Command] = {
    "prepare-labels": prepare_labels,
    "preprocess": preprocess,
    "qc": qc,
    "folds": folds,
    "features": features,
}


def run_all(config: Config, args: argparse.Namespace) -> int:
    """Run every step in order and stop at the first one that fails."""
    for name, command in PIPELINE.items():
        print(f"== {name}")
        code = command(config, args)
        if code != 0:
            print(f"{name} failed", file=sys.stderr)
            return code
    return 0


def _train(
    config: Config,
    args: argparse.Namespace,
    model_name: str,
    processed_dir: Path,
    run_name: str,
) -> None:
    """Cross-validate one model and print its summary."""
    from .models.trainer import TrainSettings, pick_device, run_cv_training

    labels = read_labels(config.paths.labels_csv)
    folds_table = pd.read_csv(config.paths.folds_csv)
    repeats = sorted(set(folds_table["repeat"])) if args.all_repeats else [args.repeat]
    predictions = run_cv_training(
        labels,
        folds_table,
        processed_dir,
        config.paths.reports_dir / "models",
        config.preprocessing,
        model_name,
        TrainSettings(
            epochs=args.epochs, batch_size=args.batch_size, pretrained=not args.no_pretrained
        ),
        seed=config.seed,
        repeats=repeats,
        device=pick_device(args.device),
        run_name=run_name,
    )
    print(f"== {run_name}")
    print(summarize_fold_metrics(predictions).round(3).to_string())


def train(config: Config, args: argparse.Namespace) -> int:
    """Train the chosen models on the cross-validation folds."""
    for name in [args.model] if args.model else MODEL_CHOICES:
        _train(config, args, name, config.paths.processed_dir, name)
    return 0


def evaluate(config: Config, _args: argparse.Namespace) -> int:
    """Put the trained models and the baselines into one predictions and one summary table."""
    paths = config.paths
    labels = read_labels(paths.labels_csv)
    folds_table = pd.read_csv(paths.folds_csv)
    models = {
        file.stem.removeprefix("predictions_"): pd.read_csv(file)
        for file in sorted((paths.reports_dir / "models").glob("predictions_*.csv"))
    }
    if models:
        # Baselines use the same repeats as the models, or the comparison is unfair.
        used = pd.concat(models.values())["repeat"].unique()
        folds_table = pd.DataFrame(folds_table[folds_table["repeat"].isin(list(used))])
    baselines = {
        name: cv_predictions(
            labels, folds_table, columns, [c for c in columns if c == "recon_method"]
        )
        for name, columns in CONFOUNDER_BASELINES.items()
    }
    baselines["tissue_volumes"] = feature_baseline_predictions(
        labels, pd.read_csv(paths.features_csv), folds_table
    )
    runs = {**baselines, **models}
    out_dir = paths.reports_dir / "evaluation"
    predictions = pd.concat([part.assign(model=name) for name, part in runs.items()])
    _write_csv(predictions, out_dir / "predictions.csv")
    summary = pd.concat(
        [
            summarize_fold_metrics(part).reset_index().assign(model=name)
            for name, part in runs.items()
        ]
    )
    _write_csv(summary, out_dir / "summary.csv")
    print(summary.pivot(index="model", columns="metric", values="mean").round(3).to_string())
    return 0


def _parser() -> argparse.ArgumentParser:
    """Build the argument parser: a shared ``--config`` and one subparser per command."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="YAML config (default: configs/default.yaml)",
    )
    parser = argparse.ArgumentParser(prog="fmri", description=DESCRIPTION)
    sub = parser.add_subparsers(dest="command", required=True)
    helps = {
        "prepare-labels": "build data/labels.csv from the archive and the participants tables",
        "preprocess": "fill the preprocessing cache (idempotent)",
        "qc": "write one QC montage per class to reports/qc",
        "folds": "write data/folds.csv",
        "features": "write data/features.csv and a sanity plot",
    }
    for name, command in PIPELINE.items():
        step = sub.add_parser(name, parents=[common], help=helps[name])
        step.set_defaults(handler=command)
        if name == "qc":
            step.add_argument("--per-class", type=int, default=8, help="subjects per class")
    everything = sub.add_parser("all", parents=[common], help="run every step in order")
    everything.set_defaults(handler=run_all, per_class=8)

    training = argparse.ArgumentParser(add_help=False)
    repeats = training.add_mutually_exclusive_group()
    repeats.add_argument("--repeat", type=int, default=0, help="which repetition (default 0)")
    repeats.add_argument("--all-repeats", action="store_true", help="run every repetition")
    training.add_argument("--epochs", type=int, default=30, help="maximum epochs (default 30)")
    training.add_argument("--batch-size", type=int, default=4, help="default 4")
    training.add_argument("--no-pretrained", action="store_true", help="random ResNet weights")
    device = argparse.ArgumentParser(add_help=False)
    device.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")

    step = sub.add_parser("train", parents=[common, training, device], help="train the models")
    step.add_argument("--model", choices=MODEL_CHOICES, help="default: all four")
    step.set_defaults(handler=train)
    step = sub.add_parser("evaluate", parents=[common], help="compare models and baselines")
    step.set_defaults(handler=evaluate)
    add_xai_commands(sub, common, training, device, _train)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line.

    Args:
        argv: Arguments without the program name; ``sys.argv[1:]`` if None.

    Returns:
        The exit code: 0 on success, 1 if a required file is missing or a value is invalid
        (the reason goes to stderr). Wrong usage exits with code 2 through argparse.
    """
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        return args.handler(load_config(args.config), args)
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
