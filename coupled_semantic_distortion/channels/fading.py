"""Unit-power block Rayleigh fading with fixed receiver noise power.

Real equivalent of coherent transmission with perfect receiver phase/CSI:
    a = sqrt((g1**2 + g2**2)/2), y = a*x + sigma*eps.
One a is held over all real symbols in one codeword. E[a**2] = 1.
The encoder normalizes each codeword to unit average power. Consequently
sigma**2 = 10**(-snr_db/10) is fixed, independent of the instantaneous fade.
Zero-forcing equalization returns x + sigma*eps/a. There is no operational
fade clipping or outage removal. The only clamp avoids division by exact
floating-point zero; it is the dtype's smallest positive normal number.
"""

import math
import torch
from .base import BaseChannel


class RayleighFadingChannel(BaseChannel):
    supports_explicit_fading = True
    model_version = "unit_power_coherent_real_block_rayleigh_fixed_noise_v1"

    def __init__(self, snr_db: float = 8.0, equalize: bool = True):
        super().__init__()
        self.snr_db = float(snr_db)
        self.equalize = bool(equalize)
        if not math.isfinite(self.snr_db):
            raise ValueError("snr_db must be finite")

    @staticmethod
    def amplitude(standard_fading: torch.Tensor) -> torch.Tensor:
        if standard_fading.ndim != 2 or standard_fading.shape[1] != 2:
            raise ValueError("standard_fading must have shape (batch, 2)")
        return (
            standard_fading.square()
            .mean(dim=1, keepdim=True)
            .sqrt()
            .clamp_min(torch.finfo(standard_fading.dtype).tiny)
        )

    def forward(
        self,
        symbols: torch.Tensor,
        standard_noise: torch.Tensor | None = None,
        standard_fading: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if symbols.ndim != 2:
            raise ValueError("symbols must have shape (batch, channel_dim)")
        if standard_fading is None:
            standard_fading = torch.randn(
                symbols.shape[0], 2, device=symbols.device, dtype=symbols.dtype
            )
        elif standard_fading.shape != (symbols.shape[0], 2):
            raise ValueError("standard_fading must have shape (batch, 2)")
        if standard_noise is None:
            standard_noise = torch.randn_like(symbols)
        elif standard_noise.shape != symbols.shape:
            raise ValueError("standard_noise must match symbols shape")
        h = self.amplitude(standard_fading.to(device=symbols.device, dtype=symbols.dtype))
        noise = standard_noise.to(device=symbols.device, dtype=symbols.dtype)
        sigma = 10.0 ** (-self.snr_db / 20.0)
        if self.equalize:
            return symbols + sigma * noise / h
        return h * symbols + sigma * noise
