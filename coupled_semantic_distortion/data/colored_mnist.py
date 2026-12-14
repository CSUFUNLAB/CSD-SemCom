from dataclasses import dataclass
from typing import Dict, Sequence

import torch
from torch.utils.data import Dataset


@dataclass
class ColoredMNISTConfig:
    split: str
    root: str = "data"
    spurious_prob: float = 0.9
    spurious_probs: Sequence[float] | None = None
    label_noise: float = 0.25
    seed: int = 0
    download: bool = True


class ColoredMNISTDataset(Dataset):
    """Colored MNIST with a color shortcut and counterfactual color variants.

    The task label is binary: digit < 5 vs digit >= 5. The style variable is the
    foreground color and is spuriously correlated with the label in train/val.
    """

    def __init__(self, cfg: ColoredMNISTConfig):
        self.cfg = cfg
        try:
            from torchvision.datasets import MNIST
        except Exception as exc:
            raise ImportError("ColoredMNIST requires torchvision.") from exc

        train = cfg.split in {"train", "val"}
        self.base = MNIST(root=cfg.root, train=train, download=cfg.download)
        if cfg.split == "train":
            self.indices = list(range(0, 50000))
        elif cfg.split == "val":
            self.indices = list(range(50000, 60000))
        else:
            self.indices = list(range(len(self.base)))
        self.palette = torch.tensor(
            [
                [0.90, 0.10, 0.10],
                [0.10, 0.30, 0.95],
            ],
            dtype=torch.float32,
        )
        if cfg.spurious_probs is None:
            self.spurious_probs = (float(cfg.spurious_prob),)
        else:
            self.spurious_probs = tuple(float(value) for value in cfg.spurious_probs)
            if not self.spurious_probs:
                raise ValueError("spurious_probs must contain at least one environment")
        if any(value < 0.0 or value > 1.0 for value in self.spurious_probs):
            raise ValueError("all ColoredMNIST spurious probabilities must be in [0, 1]")
        if cfg.split != "train" and len(self.spurious_probs) != 1:
            raise ValueError("multiple ColoredMNIST environments are only supported for train")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        base_idx = self.indices[idx]
        image, digit = self.base[base_idx]
        rng = torch.Generator().manual_seed(self.cfg.seed + int(base_idx) * 7919)
        y = int(digit >= 5)
        if torch.rand((), generator=rng).item() < self.cfg.label_noise:
            y = 1 - y
        environment = self._environment_id(idx)
        spurious_prob = self.spurious_probs[environment]
        style = y if torch.rand((), generator=rng).item() < spurious_prob else 1 - y
        cf_style = 1 - style
        gray = torch.as_tensor(list(image.getdata()), dtype=torch.float32).view(28, 28) / 255.0
        x = self._colorize(gray, style)
        x_cf = self._colorize(gray, cf_style)
        return {
            "sample_index": torch.tensor(idx, dtype=torch.long),
            "x": x,
            "x_cf": x_cf,
            "y": torch.tensor(y, dtype=torch.long),
            "style": torch.tensor(style, dtype=torch.long),
            "style_cf": torch.tensor(cf_style, dtype=torch.long),
            "env": torch.tensor(environment, dtype=torch.long),
        }

    def _environment_id(self, idx: int) -> int:
        if self.cfg.split == "train" and len(self.spurious_probs) > 1:
            # Equal contiguous source-domain partitions are fixed before
            # DataLoader shuffling.  This reproduces the two-domain 0.9/0.8
            # ColoredMNIST resource without consulting validation or test.
            return min(len(self.spurious_probs) - 1, idx * len(self.spurious_probs) // len(self))
        return 0

    def _colorize(self, gray: torch.Tensor, style: int) -> torch.Tensor:
        color = self.palette[int(style)].view(3, 1, 1)
        return gray.unsqueeze(0).repeat(3, 1, 1) * color
