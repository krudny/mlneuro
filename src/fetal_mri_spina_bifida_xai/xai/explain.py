"""Heatmaps of every held-out subject, their attribution and overlay figures."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..config import Config
from ..data.cache import cache_paths
from ..data.dataset import FetalMRIDataset
from ..data.labels import read_labels, resolve_path
from ..data.preprocessing import preprocess_segmentation
from ..data.splits import get_fold
from ..data.transforms import eval_transforms
from ..models.nets import MODEL_NAMES, AttentionResNet, build_model, cam_layer
from ..models.trainer import weights_path
from ..viz import save_heatmap_overlays, save_tissue_share_barplot
from .attribution import boundary_share, tissue_shares
from .gradcam import attention_map, grad_cam, upsample_heatmap

logger = logging.getLogger(__name__)

# Subjects shown per overlay figure.
TOP_CASES = 3


def outcome(label: int, prob: float) -> str:
    """Name the cell of the confusion matrix.

    Args:
        label: True class.
        prob: Predicted probability of class 1.

    Returns:
        ``TP``, ``TN``, ``FP`` or ``FN``.
    """
    predicted = int(prob >= 0.5)
    return ("T" if predicted == label else "F") + ("P" if predicted else "N")


def _split_run_name(run_name: str) -> tuple[str, str]:
    """Split ``resnet18_ft_bbox`` into the model and the cache it was trained on."""
    for mode in ("bbox", "dilated"):
        if run_name.endswith(f"_{mode}"):
            return run_name.removesuffix(f"_{mode}"), mode
    return run_name, ""


def _top_cases(predictions: pd.DataFrame) -> dict[str, list[str]]:
    """The most confident correct and incorrect subjects."""
    ordered = predictions.sort_values("prob", key=lambda p: (p - 0.5).abs(), ascending=False)
    correct = (ordered["prob"] >= 0.5) == (ordered["label"] == 1)
    return {
        "correct": ordered.loc[correct, "subject_id"].head(TOP_CASES).tolist(),
        "incorrect": ordered.loc[~correct, "subject_id"].head(TOP_CASES).tolist(),
    }


def explain_run(config: Config, run_name: str, device: torch.device) -> pd.DataFrame:
    """Explain the repeat 0 predictions of one trained run, each by the model that never saw it.

    Args:
        config: The configuration.
        run_name: Name of a run in ``reports/models``.
        device: Where to run.

    Returns:
        One row per subject and method with the tissue and boundary shares.

    Raises:
        FileNotFoundError: If weights, predictions or cache files are missing.
        ValueError: If the run has no repeat 0 or an unknown model.
    """
    paths = config.paths
    models_dir = paths.reports_dir / "models"
    model_name, mask_mode = _split_run_name(run_name)
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown run '{run_name}'")
    processed_dir = paths.processed_dir / mask_mode
    predictions = pd.read_csv(models_dir / f"predictions_{run_name}.csv")
    predictions = pd.DataFrame(predictions[predictions["repeat"] == 0])
    if predictions.empty:
        raise ValueError(f"Run '{run_name}' has no predictions for repeat 0")
    probability = dict(zip(predictions["subject_id"], predictions["prob"], strict=True))
    top = _top_cases(predictions)
    wanted = {subject for subjects in top.values() for subject in subjects}
    labels = read_labels(paths.labels_csv)
    folds = pd.read_csv(paths.folds_csv)

    rows = []
    cases: dict[tuple[str, str], tuple[str, np.ndarray, np.ndarray]] = {}
    for fold in sorted(set(predictions["fold"])):
        _, held_out = get_fold(labels, folds, fold=int(fold), repeat=0)
        model = build_model(model_name, pretrained=False)
        state = torch.load(
            weights_path(models_dir, run_name, 0, int(fold)), map_location="cpu", weights_only=True
        )
        model.load_state_dict(state)
        model.to(device)
        dataset = FetalMRIDataset(
            held_out, processed_dir, eval_transforms(), preprocessing=config.preprocessing
        )
        for index, row in enumerate(held_out.to_dict("records")):
            subject, label = str(row["subject_id"]), int(row["label"])
            image = dataset[index]["image"].unsqueeze(0).to(device)
            heatmaps = {"gradcam": grad_cam(model, image, cam_layer(model))}
            if isinstance(model, AttentionResNet):
                heatmaps["attention"] = attention_map(model, image)
            # The brain edge always means the exact mask, also for an ablation run.
            mask = np.load(cache_paths(paths.processed_dir, row["image_path"]).mask)
            seg = preprocess_segmentation(
                resolve_path(paths.raw_dir, row["seg_path"]), config.preprocessing
            )
            for method, small in heatmaps.items():
                heatmap = upsample_heatmap(small, seg.shape)[0, 0].cpu().numpy()
                rows.append(
                    {
                        "model": run_name,
                        "method": method,
                        "subject_id": subject,
                        "label": label,
                        "prob": probability[subject],
                        "outcome": outcome(label, probability[subject]),
                        **tissue_shares(heatmap, seg),
                        "boundary": boundary_share(heatmap, mask),
                    }
                )
                if subject in wanted:
                    title = f"{subject} y={label} p={probability[subject]:.2f}"
                    cases[method, subject] = (title, image[0, 0].cpu().numpy(), heatmap)
        logger.info("%s: explained fold %d", run_name, fold)

    for method in sorted({method for method, _ in cases}):
        for kind, subjects in top.items():
            if subjects:
                save_heatmap_overlays(
                    [cases[method, subject] for subject in subjects],
                    paths.reports_dir / "xai" / f"{run_name}_{method}_{kind}.png",
                    f"{run_name}, {method}, {kind}",
                )
    return pd.DataFrame(rows)


def run_explain(config: Config, run_names: list[str], device: torch.device) -> Path:
    """Explain several runs and write ``tissue_shares.csv`` and its bar plot.

    Args:
        config: The configuration.
        run_names: Runs in ``reports/models``.
        device: Where to run.

    Returns:
        The CSV file.
    """
    shares = pd.concat([explain_run(config, name, device) for name in run_names])
    out_dir = config.paths.reports_dir / "xai"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "tissue_shares.csv"
    shares.to_csv(path, index=False)
    save_tissue_share_barplot(shares, out_dir / "tissue_shares.png")
    return path
