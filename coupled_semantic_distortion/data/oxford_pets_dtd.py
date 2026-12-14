from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


@dataclass
class OxfordPetsDTDConfig:
    split: str
    manifest_path: str
    image_size: int = 224
    imagenet_normalize: bool = True
    train_augment: bool = True
    seed: int = 0


class OxfordPetsDTDDataset(Dataset):
    """Same-pet foreground pairs with real DTD texture backgrounds.

    The immutable manifest fixes the Oxford source identity, task target,
    factual/counterfactual texture style, and split-specific DTD donor paths
    before model training.  The task can be the binary cat/dog pilot or the
    pre-registered 37-breed benchmark.  Oxford trimap value 1 is hard
    foreground, value 2 is background, and value 3 is an antialiased boundary.
    """

    def __init__(self, cfg: OxfordPetsDTDConfig):
        if cfg.split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown Oxford-Pets-DTD split: {cfg.split!r}")
        self.cfg = cfg
        self.manifest_path = Path(cfg.manifest_path)
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Oxford-Pets-DTD manifest not found: {self.manifest_path}")
        payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if payload.get("artifact_type") != "oxford_pets_dtd_pair_manifest_v1":
            raise ValueError(f"Unexpected pair manifest type: {self.manifest_path}")
        if payload.get("split") != cfg.split:
            raise ValueError(
                f"Manifest split {payload.get('split')!r} does not match {cfg.split!r}"
            )
        self.records = payload.get("records", [])
        if not self.records:
            raise ValueError(f"No records in {self.manifest_path}")
        source_ids = [str(record["source_id"]) for record in self.records]
        if len(source_ids) != len(set(source_ids)):
            raise ValueError(f"Duplicate Oxford source identity in {self.manifest_path}")
        try:
            from torchvision import transforms
        except Exception as exc:
            raise ImportError("OxfordPetsDTDDataset requires torchvision") from exc
        resize_size = round(cfg.image_size * 256 / 224)
        transform_steps = [
            transforms.Resize(resize_size),
            transforms.CenterCrop(cfg.image_size),
            transforms.ToTensor(),
        ]
        if cfg.imagenet_normalize:
            transform_steps.append(
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                )
            )
        self.transform = transforms.Compose(transform_steps)
        self.train_crop_scale = (0.7, 1.0)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        record = self.records[idx]
        factual, counterfactual, _ = self.compose_pair(idx)
        x, x_cf = self._transform_pair(factual, counterfactual, idx)
        return {
            "sample_index": torch.tensor(idx, dtype=torch.long),
            "label_available": torch.tensor(
                bool(record.get("label_available", True)), dtype=torch.bool
            ),
            "x": x,
            "x_cf": x_cf,
            "y": torch.tensor(int(record["y"]), dtype=torch.long),
            "style": torch.tensor(int(record["style"]), dtype=torch.long),
            "style_cf": torch.tensor(int(record["style_cf"]), dtype=torch.long),
            "env": torch.tensor(int(record["style"]), dtype=torch.long),
            "cf_y": torch.tensor(int(record["y"]), dtype=torch.long),
            "cf_pair_valid": torch.tensor(True, dtype=torch.bool),
            "cf_is_same_instance": torch.tensor(True, dtype=torch.bool),
            "pair_weight": torch.tensor(1.0, dtype=torch.float32),
        }

    def compose_pair(self, idx: int) -> tuple[Image.Image, Image.Image, Image.Image]:
        record = self.records[idx]
        paths = {
            key: Path(record[key]) for key in ("pet_image", "trimap", "background", "background_cf")
        }
        for key, path in paths.items():
            if not path.exists():
                raise FileNotFoundError(f"Missing {key} for {record['source_id']}: {path}")
        with Image.open(paths["pet_image"]) as handle:
            pet = handle.convert("RGB").copy()
        with Image.open(paths["trimap"]) as handle:
            trimap = handle.convert("L").resize(pet.size, Image.Resampling.NEAREST)
        with Image.open(paths["background"]) as handle:
            background = handle.convert("RGB").resize(pet.size, Image.Resampling.BILINEAR)
        with Image.open(paths["background_cf"]) as handle:
            background_cf = handle.convert("RGB").resize(pet.size, Image.Resampling.BILINEAR)
        alpha = self.trimap_to_alpha(trimap)
        factual = Image.composite(pet, background, alpha)
        counterfactual = Image.composite(pet, background_cf, alpha)
        return factual, counterfactual, alpha

    @staticmethod
    def trimap_to_alpha(trimap: Image.Image) -> Image.Image:
        values = np.asarray(trimap, dtype=np.uint8)
        unknown = set(np.unique(values).tolist()) - {1, 2, 3}
        if unknown:
            raise ValueError(f"Unexpected Oxford trimap values: {sorted(unknown)}")
        alpha = np.zeros_like(values, dtype=np.uint8)
        alpha[values == 1] = 255
        alpha[values == 3] = 128
        return Image.fromarray(alpha, mode="L")

    def _transform_pair(
        self,
        x: Image.Image,
        x_cf: Image.Image,
        idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cfg.split != "train" or not self.cfg.train_augment:
            return self.transform(x), self.transform(x_cf)

        from torchvision.transforms import InterpolationMode, RandomResizedCrop
        from torchvision.transforms import functional as TF

        state = random.getstate()
        random.seed(self.cfg.seed * 1_000_003 + idx)
        try:
            top, left, height, width = RandomResizedCrop.get_params(
                x, scale=self.train_crop_scale, ratio=(3.0 / 4.0, 4.0 / 3.0)
            )
            flip = random.random() < 0.5
        finally:
            random.setstate(state)

        def apply(image: Image.Image) -> torch.Tensor:
            image = TF.resized_crop(
                image,
                top,
                left,
                height,
                width,
                (self.cfg.image_size, self.cfg.image_size),
                InterpolationMode.BILINEAR,
                antialias=True,
            )
            if flip:
                image = TF.hflip(image)
            tensor = TF.to_tensor(image)
            if self.cfg.imagenet_normalize:
                tensor = TF.normalize(
                    tensor,
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                )
            return tensor

        return apply(x), apply(x_cf)
