import torch
from torch import nn


class BaseChannel(nn.Module):
    def forward(self, symbols: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def snr_db_to_noise_std(snr_db: float, signal_power: torch.Tensor) -> torch.Tensor:
    snr_linear = 10.0 ** (float(snr_db) / 10.0)
    noise_power = signal_power / snr_linear
    return torch.sqrt(noise_power.clamp_min(1e-12))
