from collections.abc import Sequence

import torch
from torch import nn


class TaskHead(nn.Module):
    def __init__(
        self,
        semantic_dim: int,
        num_classes: int,
        hidden_dim: int = 128,
        feature_mask_indices: Sequence[int] | None = None,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(semantic_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_classes),
        )
        feature_mask = torch.ones(hidden_dim)
        if feature_mask_indices is not None:
            normalized = sorted({int(index) for index in feature_mask_indices})
            if normalized and (normalized[0] < 0 or normalized[-1] >= hidden_dim):
                raise ValueError(
                    f"feature mask indices must lie in [0, {hidden_dim}), got {normalized}"
                )
            feature_mask[normalized] = 0.0
        # Non-persistent by design: the mask is declared by the frozen config,
        # while old checkpoints retain exactly the same state-dict keys.
        self.register_buffer("feature_mask", feature_mask, persistent=False)

    def hidden_features(self, z):
        return self.net[1](self.net[0](z))

    @property
    def final_linear(self) -> nn.Linear:
        return self.net[2]

    def forward(self, z):
        features = self.hidden_features(z)
        return self.final_linear(features * self.feature_mask)
