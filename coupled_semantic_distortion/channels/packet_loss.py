import torch

from .base import BaseChannel


class PacketLossChannel(BaseChannel):
    def __init__(self, drop_prob: float = 0.1):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, symbols: torch.Tensor) -> torch.Tensor:
        keep = (torch.rand_like(symbols) > self.drop_prob).float()
        return symbols * keep
