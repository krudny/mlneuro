import torch
from torch import nn

# ------------------ training ----------------


def eight_samples() -> tuple[torch.Tensor, torch.Tensor]:
    """Four noise volumes and four with a bright cube, labelled 0 and 1."""
    images = torch.randn((8, 1, 32, 32, 32), generator=torch.Generator().manual_seed(0))
    images[4:, :, 8:24, 8:24, 8:24] += 3.0
    return images, torch.tensor([0.0] * 4 + [1.0] * 4)


def losses_while_fitting(model: nn.Module, steps: int) -> list[float]:
    """Full-batch AdamW steps on :func:`eight_samples`; the training loss before each step."""
    images, labels = eight_samples()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(trainable, lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()
    model.train()
    losses = []
    for _ in range(steps):
        optimiser.zero_grad()
        loss = criterion(model(images).squeeze(1), labels)
        loss.backward()
        optimiser.step()
        losses.append(loss.item())
    return losses
