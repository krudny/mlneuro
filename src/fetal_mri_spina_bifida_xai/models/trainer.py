"""Training with early stopping and cross-validation over the shared folds."""

import copy
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader

from ..config import PreprocessingConfig
from ..data.dataset import FetalMRIDataset
from ..data.splits import get_fold
from ..data.transforms import eval_transforms, train_transforms
from .nets import build_model

logger = logging.getLogger(__name__)

PREDICTION_COLUMNS = ["subject_id", "repeat", "fold", "label", "prob"]
VALIDATION_SHARE = 0.2
# The network trained from scratch takes larger steps than the pretrained ones.
LEARNING_RATES = {"small_cnn": 1e-3}
DEFAULT_LEARNING_RATE = 1e-4


@dataclass(frozen=True, slots=True)
class TrainSettings:
    """Training hyperparameters."""

    epochs: int = 30
    batch_size: int = 4
    patience: int = 7
    weight_decay: float = 1e-4
    pretrained: bool = True


def pick_device(name: str = "auto") -> torch.device:
    """Choose the device.

    Args:
        name: A torch device name, or ``auto`` for CUDA, then Apple MPS, then CPU.

    Returns:
        The device.
    """
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def predict(model: nn.Module, dataset: FetalMRIDataset, device: torch.device) -> list[float]:
    """Probability of spina bifida for every item, in dataset order.

    Args:
        model: A trained model.
        dataset: The items to score.
        device: Where to run.

    Returns:
        One probability per item.
    """
    model.eval()
    with torch.no_grad():
        return [
            float(torch.sigmoid(model(item["image"].unsqueeze(0).to(device))).item())
            for item in (dataset[i] for i in range(len(dataset)))
        ]


def _loss(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            logits = model(batch["image"].to(device)).squeeze(1)
            labels = batch["label"].float().to(device)
            total += float(
                nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction="sum")
            )
            count += len(labels)
    return total / count


def train_fold(
    model: nn.Module,
    train_labels: pd.DataFrame,
    processed_dir: Path,
    preprocessing: PreprocessingConfig,
    settings: TrainSettings,
    *,
    learning_rate: float,
    seed: int,
    device: torch.device,
) -> nn.Module:
    """Train on one training fold, stopping early on a validation split taken from it.

    Args:
        model: The model to train.
        train_labels: Labels rows of the training fold.
        processed_dir: The preprocessing cache.
        preprocessing: The settings of the cache.
        settings: Hyperparameters.
        learning_rate: AdamW step size.
        seed: Seed of the validation split, the shuffling and the augmentation.
        device: Where to train.

    Returns:
        The model with the weights of its best validation epoch.
    """
    fit_rows, validation_rows = train_test_split(
        np.arange(len(train_labels)),
        # At least one subject of each class, also for tiny folds.
        test_size=max(round(VALIDATION_SHARE * len(train_labels)), 2),
        stratify=train_labels["label"],
        random_state=seed,
    )
    fit = FetalMRIDataset(
        train_labels.iloc[fit_rows],
        processed_dir,
        train_transforms(seed),
        preprocessing=preprocessing,
    )
    validation = FetalMRIDataset(
        train_labels.iloc[validation_rows],
        processed_dir,
        eval_transforms(),
        preprocessing=preprocessing,
    )
    fit_loader = DataLoader(
        fit,
        batch_size=settings.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        # Batch norm cannot train on a batch of one.
        drop_last=len(fit) % settings.batch_size == 1,
    )
    validation_loader = DataLoader(validation, batch_size=settings.batch_size)

    model.to(device)
    optimiser = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=settings.weight_decay,
    )
    criterion = nn.BCEWithLogitsLoss()
    best_loss, best_state, waited = float("inf"), copy.deepcopy(model.state_dict()), 0
    for epoch in range(settings.epochs):
        model.train()
        for batch in fit_loader:
            optimiser.zero_grad()
            logits = model(batch["image"].to(device)).squeeze(1)
            criterion(logits, batch["label"].float().to(device)).backward()
            optimiser.step()
        loss = _loss(model, validation_loader, device)
        logger.info("epoch %d: validation loss %.4f", epoch + 1, loss)
        if loss < best_loss:
            best_loss, best_state, waited = loss, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited >= settings.patience:
                break
    model.load_state_dict(best_state)
    return model


def weights_path(out_dir: Path, run_name: str, repeat: int, fold: int) -> Path:
    """Name the weights file of one fold.

    Args:
        out_dir: Folder of the trained models.
        run_name: Model name, plus a suffix for ablation runs.
        repeat: Repetition of the cross-validation.
        fold: Held-out fold.

    Returns:
        The path.
    """
    return out_dir / f"{run_name}_r{repeat}_f{fold}.pt"


def run_cv_training(
    labels: pd.DataFrame,
    folds: pd.DataFrame,
    processed_dir: Path,
    out_dir: Path,
    preprocessing: PreprocessingConfig,
    model_name: str,
    settings: TrainSettings,
    *,
    seed: int,
    repeats: Sequence[int],
    device: torch.device,
    run_name: str | None = None,
) -> pd.DataFrame:
    """Train one model on every fold and save its weights and out-of-fold predictions.

    Args:
        labels: The labels table.
        folds: The folds table.
        processed_dir: The preprocessing cache.
        out_dir: Where to write weights and ``predictions_<run_name>.csv``.
        preprocessing: The settings of the cache.
        model_name: A name accepted by :func:`build_model`.
        settings: Hyperparameters.
        seed: The global seed.
        repeats: Which repetitions to run.
        device: Where to train.
        run_name: Name used in the file names; defaults to ``model_name``.

    Returns:
        The predictions with the columns :data:`PREDICTION_COLUMNS`.
    """
    name = run_name or model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for repeat in repeats:
        for fold in sorted(set(folds.loc[folds["repeat"] == repeat, "fold"])):
            logger.info("%s: repeat %d, fold %d", name, repeat, fold)
            train_rows, held_out = get_fold(labels, folds, fold=fold, repeat=repeat)
            torch.manual_seed(seed)
            model = train_fold(
                build_model(model_name, settings.pretrained),
                train_rows,
                processed_dir,
                preprocessing,
                settings,
                learning_rate=LEARNING_RATES.get(model_name, DEFAULT_LEARNING_RATE),
                seed=seed,
                device=device,
            )
            torch.save(model.state_dict(), weights_path(out_dir, name, repeat, fold))
            dataset = FetalMRIDataset(
                held_out, processed_dir, eval_transforms(), preprocessing=preprocessing
            )
            for row, prob in zip(
                held_out.to_dict("records"), predict(model, dataset, device), strict=True
            ):
                rows.append(
                    {
                        "subject_id": row["subject_id"],
                        "repeat": repeat,
                        "fold": int(fold),
                        "label": int(row["label"]),
                        "prob": prob,
                    }
                )
    predictions = pd.DataFrame(rows, columns=pd.Index(PREDICTION_COLUMNS))
    predictions.to_csv(out_dir / f"predictions_{name}.csv", index=False)
    return predictions
