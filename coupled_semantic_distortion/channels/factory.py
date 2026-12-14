from typing import Dict
import math

from .awgn import AWGNChannel
from .fading import RayleighFadingChannel
from .packet_loss import PacketLossChannel


def apply_snr_override(config: Dict, snr_db: float | None) -> None:
    """Apply an explicit CLI override even when the recipe uses the default SNR."""
    if snr_db is None:
        return
    if not math.isfinite(snr_db):
        raise ValueError("--snr-db must be finite")
    channel_cfg = config.setdefault("channel", {})
    if channel_cfg.get("name", "awgn").lower() not in {"awgn", "rayleigh"}:
        raise ValueError("--snr-db requires an AWGN or Rayleigh channel")
    channel_cfg["snr_db"] = float(snr_db)


def build_channel(config: Dict):
    channel_cfg = config.get("channel", {})
    name = channel_cfg.get("name", "awgn").lower()
    if name == "awgn":
        return AWGNChannel(snr_db=channel_cfg.get("snr_db", 8.0))
    if name == "rayleigh":
        return RayleighFadingChannel(
            snr_db=channel_cfg.get("snr_db", 8.0),
            equalize=channel_cfg.get("equalize", True),
        )
    if name == "packet_loss":
        return PacketLossChannel(drop_prob=channel_cfg.get("drop_prob", 0.1))
    raise ValueError(f"Unknown channel: {name}")
