import torch

from .base import BaseChannel, snr_db_to_noise_std


class AWGNChannel(BaseChannel):
    def __init__(self, snr_db: float = 8.0):
        super().__init__()
        self.snr_db = float(snr_db)

    def forward(
        self,
        symbols: torch.Tensor,
        standard_noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        power = symbols.pow(2).mean(dim=1, keepdim=True)
        noise_std = snr_db_to_noise_std(self.snr_db, power)
        if standard_noise is None:
            standard_noise = torch.randn_like(symbols)
        elif standard_noise.shape != symbols.shape:
            raise ValueError(
                "standard_noise must match symbols shape: "
                f"noise={tuple(standard_noise.shape)}, symbols={tuple(symbols.shape)}"
            )
        noise = standard_noise.to(device=symbols.device, dtype=symbols.dtype) * noise_std
        return symbols + noise
