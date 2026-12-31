import torch
from torch import Tensor, nn

from fetal_mri_spina_bifida_xai.models.nets import AttentionResNet

# ------------------ toy models ----------------


class TwoChannelModel(nn.Module):
    """Channel 0 is the image, channel 1 its negative; the logit is the mean of one of them."""

    def __init__(self, channel: int) -> None:
        super().__init__()
        self.conv = nn.Conv3d(1, 2, kernel_size=1, bias=False)
        self.fc = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            self.conv.weight.copy_(torch.tensor([1.0, -1.0]).view(2, 1, 1, 1, 1))
            self.fc.weight.zero_()
            self.fc.weight[0, channel] = 1.0

    def forward(self, x: Tensor) -> Tensor:
        return self.fc(self.conv(x).mean(dim=(2, 3, 4)))


class EchoAttention(AttentionResNet):
    """An attention model whose attention is its input, so the normalisation can be checked."""

    def __init__(self) -> None:
        nn.Module.__init__(self)

    def _frozen(self) -> tuple[nn.Module, ...]:
        return ()

    def forward_with_attention(self, x: Tensor) -> tuple[Tensor, Tensor]:
        return torch.zeros(len(x), 1), x
