import torch
from torch import nn


class ChannelEncoder(nn.Module):
    def __init__(self, semantic_dim: int = 64, channel_dim: int = 32, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(semantic_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, channel_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        symbols = self.net(z)
        power = symbols.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-6)
        return symbols / power


class ChannelDecoder(nn.Module):
    def __init__(self, channel_dim: int = 32, semantic_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(channel_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, semantic_dim),
        )

    def forward(self, received: torch.Tensor) -> torch.Tensor:
        return self.net(received)
