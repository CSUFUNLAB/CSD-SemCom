from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict

import torch
from torch.utils.data import Dataset


@dataclass
class CelebAWILDSConfig:
    split: str
    root: str
    image_size: int = 224
    seed: int = 0
    train_augment: bool = True
    imagenet_normalize: bool = True
    include_counterfactual: bool = True


class CelebAWILDSDataset(Dataset):
    """Official WILDS CelebA split with deterministic matched nuisance pairs.

    Task: BlondHair. Style/group nuisance: Male. The paired image has the same
    task label and opposite style, but is a different person; it is therefore a
    matched-pair proxy rather than an instance-level counterfactual.
    """

    def __init__(self, cfg: CelebAWILDSConfig):
        self.cfg = cfg
        try:
            from wilds import get_dataset
        except ImportError as exc:
            raise ImportError("CelebAWILDSDataset requires wilds==2.0.0.") from exc
        self.dataset = get_dataset(dataset="celebA", root_dir=cfg.root, download=False)
        split_id = self.dataset.split_dict[cfg.split]
        self.indices = [
            idx for idx, value in enumerate(self.dataset.split_array) if int(value) == split_id
        ]
        self.labels = self.dataset.y_array.long()
        self.styles = self.dataset.metadata_array[:, 0].long()
        self.pairs: list[int] | None = None
        if cfg.include_counterfactual:
            buckets: dict[tuple[int, int], list[int]] = {}
            for idx in self.indices:
                buckets.setdefault((int(self.labels[idx]), int(self.styles[idx])), []).append(idx)
            self.pairs = []
            for position, idx in enumerate(self.indices):
                key = (int(self.labels[idx]), 1 - int(self.styles[idx]))
                candidates = buckets.get(key)
                if not candidates:
                    raise RuntimeError(
                        f"CelebA split={cfg.split} lacks opposite-style pair for {key}"
                    )
                self.pairs.append(candidates[(position + cfg.seed) % len(candidates)])
        self._build_transforms()

    def _build_transforms(self):
        from torchvision import transforms

        resize = round(self.cfg.image_size * 256 / 224)
        tail = [transforms.ToTensor()]
        if self.cfg.imagenet_normalize:
            tail.append(
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                )
            )
        self.eval_transform = transforms.Compose(
            [transforms.Resize(resize), transforms.CenterCrop(self.cfg.image_size), *tail]
        )
        self.tensor_tail = transforms.Compose(tail)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position: int) -> Dict[str, torch.Tensor]:
        idx = self.indices[position]
        image, y, metadata = self.dataset[idx]
        if not self.cfg.include_counterfactual:
            return {
                # Stable split-local index for train-only method artifacts. It
                # is not a task, group, or identity label.
                "sample_index": torch.tensor(position, dtype=torch.long),
                "x": self._transform_factual(image, position),
                "y": y.long(),
                "style": metadata[0].long(),
                "env": torch.tensor(self.dataset.split_dict[self.cfg.split]),
            }
        if self.pairs is None:
            raise RuntimeError("CelebA counterfactual pairs were not initialized")
        pair_idx = self.pairs[position]
        pair_image, pair_y, pair_metadata = self.dataset[pair_idx]
        if int(pair_y) != int(y) or int(pair_metadata[0]) == int(metadata[0]):
            raise RuntimeError("Invalid CelebA matched pair.")
        x, x_cf = self._transform_pair(image, pair_image, position)
        return {
            # Stable split-local index for train-only method artifacts. It is
            # not a task, group, or identity label.
            "sample_index": torch.tensor(position, dtype=torch.long),
            "x": x,
            "x_cf": x_cf,
            "y": y.long(),
            "style": metadata[0].long(),
            "style_cf": pair_metadata[0].long(),
            "env": torch.tensor(self.dataset.split_dict[self.cfg.split]),
            "cf_is_same_instance": torch.tensor(False),
        }

    def _augmentation_params(self, image, position):
        from torchvision.transforms import RandomResizedCrop

        state = random.getstate()
        random.seed(self.cfg.seed * 1_000_003 + position)
        try:
            top, left, height, width = RandomResizedCrop.get_params(
                image, scale=(0.7, 1.0), ratio=(0.75, 1.3333333333)
            )
            flip = random.random() < 0.5
        finally:
            random.setstate(state)
        return top, left, height, width, flip

    def _apply_train_transform(self, value, params):
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms import functional as TF

        top, left, height, width, flip = params
        value = TF.resized_crop(
            value,
            top,
            left,
            height,
            width,
            (self.cfg.image_size, self.cfg.image_size),
            InterpolationMode.BILINEAR,
            antialias=True,
        )
        if flip:
            value = TF.hflip(value)
        return self.tensor_tail(value)

    def _transform_factual(self, image, position):
        if self.cfg.split != "train" or not self.cfg.train_augment:
            return self.eval_transform(image)
        return self._apply_train_transform(image, self._augmentation_params(image, position))

    def _transform_pair(self, image, pair_image, position):
        if self.cfg.split != "train" or not self.cfg.train_augment:
            return self.eval_transform(image), self.eval_transform(pair_image)
        params = self._augmentation_params(image, position)
        return (
            self._apply_train_transform(image, params),
            self._apply_train_transform(pair_image, params),
        )
