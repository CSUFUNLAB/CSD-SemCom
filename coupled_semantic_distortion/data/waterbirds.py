from __future__ import annotations

import csv
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset


@dataclass
class WaterbirdsConfig:
    split: str
    root: str = "data/waterbirds"
    image_size: int = 224
    seed: int = 0
    imagenet_normalize: bool = False
    train_augment: bool = False
    counterfactual_mode: str = "matched_pair"
    segmentation_root: str | None = None
    mask_blur_radius: float = 1.0
    mask_morphology: str = "none"
    mask_morphology_fraction: float = 0.0
    counterfactual_invalid_fraction: float = 0.0
    counterfactual_invalid_seed: int = 20260719
    counterfactual_invalid_mode: str = "opposite_label_image"
    pair_weight_mode: str = "uniform"
    counterfactual_assignment_manifest: str | None = None


class WaterbirdsDataset(Dataset):
    """Waterbirds/CUB-style spurious background dataset.

    Expected files:
      root/metadata.csv
      root/<img_filename or path from metadata>

    The metadata must contain label columns compatible with common Waterbirds
    releases: `y` for bird class, `place` for background, and `split` as
    train/val/test or 0/1/2.

    Counterfactual modes:
      matched_pair: legacy same-label, different-background image proxy.
      same_instance_background: preserve the original bird pixels using the
        official CUB mask and replace only the background with a deterministic
        opposite-background donor. Missing masks fail fast.
      same_species_cross_instance: use another image from the same CUB species
        and the opposite Waterbirds place when available. Sources without such
        a split-local candidate receive a deterministic same-species fallback
        marked invalid so callers can mask its consistency loss.
    """

    SPLIT_ALIASES = {
        "train": {"train", "0", 0},
        "val": {"val", "valid", "validation", "1", 1},
        "test": {"test", "2", 2},
    }

    def __init__(self, cfg: WaterbirdsConfig):
        self.cfg = cfg
        self.root = Path(cfg.root)
        metadata_path = self.root / "metadata.csv"
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Waterbirds metadata not found: {metadata_path}. "
                "Download/extract Waterbirds so metadata.csv is under data.root."
            )
        self.rows = self._read_rows(metadata_path)
        if cfg.counterfactual_mode not in {
            "matched_pair",
            "same_instance_background",
            "same_species_cross_instance",
        }:
            raise ValueError(f"Unknown Waterbirds counterfactual_mode={cfg.counterfactual_mode!r}")
        if not 0.0 <= cfg.counterfactual_invalid_fraction <= 1.0:
            raise ValueError("counterfactual_invalid_fraction must be in [0, 1]")
        if cfg.counterfactual_invalid_mode != "opposite_label_image":
            raise ValueError("counterfactual_invalid_mode must be 'opposite_label_image'")
        if cfg.mask_morphology not in {"none", "erode", "dilate"}:
            raise ValueError("mask_morphology must be none, erode, or dilate")
        if not 0.0 <= cfg.mask_morphology_fraction <= 0.25:
            raise ValueError("mask_morphology_fraction must be in [0, 0.25]")
        if cfg.mask_morphology == "none" and cfg.mask_morphology_fraction != 0.0:
            raise ValueError("mask_morphology_fraction must be zero when morphology is none")
        if cfg.mask_morphology != "none" and cfg.mask_morphology_fraction <= 0.0:
            raise ValueError("erode/dilate morphology requires a positive fraction")
        if cfg.pair_weight_mode not in {"uniform", "oracle_validity"}:
            raise ValueError("pair_weight_mode must be uniform or oracle_validity")
        if (
            cfg.counterfactual_invalid_fraction > 0
            and cfg.counterfactual_mode != "same_instance_background"
        ):
            raise ValueError("validity contamination is only defined for same_instance_background")
        self.segmentation_root = (
            Path(cfg.segmentation_root) if cfg.segmentation_root is not None else None
        )
        if cfg.counterfactual_mode == "same_instance_background":
            if self.segmentation_root is None or not self.segmentation_root.exists():
                raise FileNotFoundError(
                    "same_instance_background requires an existing data.segmentation_root "
                    "containing official CUB segmentation PNG files."
                )
        self.valid_pair_indices, self.base_pair_validity = self._build_pair_indices()
        self.invalid_pair_indices = (
            self._build_invalid_pair_indices()
            if cfg.counterfactual_invalid_fraction > 0
            else list(self.valid_pair_indices)
        )
        self.pair_validity = self._build_pair_validity()
        self.pair_indices = [
            (
                self.valid_pair_indices[idx]
                if self.pair_validity[idx]
                else self.invalid_pair_indices[idx]
            )
            for idx in range(len(self.rows))
        ]
        if cfg.counterfactual_assignment_manifest is not None:
            self._verify_assignment_manifest(Path(cfg.counterfactual_assignment_manifest))
        try:
            from torchvision import transforms
        except Exception as exc:
            raise ImportError("WaterbirdsDataset requires torchvision.") from exc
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
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.rows[idx]
        pair = self.rows[self.pair_indices[idx]]
        x_image = self._open_image(row["path"])
        pair_image = self._open_image(pair["path"])
        pair_is_valid = self.pair_validity[idx]
        if self.cfg.counterfactual_mode == "same_instance_background" and pair_is_valid:
            mask = self._load_mask(row["path"], x_image.size)
            x_cf_image = self._replace_background(x_image, pair_image, mask)
        else:
            x_cf_image = pair_image
        x, x_cf = self._transform_pair(x_image, x_cf_image, idx)
        return {
            # Stable split-local row index used to align train-only artifacts
            # such as XRM held-out logits. It is never a label or group signal.
            "sample_index": torch.tensor(idx, dtype=torch.long),
            "x": x,
            "x_cf": x_cf,
            "y": torch.tensor(row["y"], dtype=torch.long),
            "style": torch.tensor(row["style"], dtype=torch.long),
            "style_cf": torch.tensor(pair["style"], dtype=torch.long),
            "cf_y": torch.tensor(pair["y"] if not pair_is_valid else row["y"], dtype=torch.long),
            "cf_pair_valid": torch.tensor(pair_is_valid, dtype=torch.bool),
            "pair_weight": torch.tensor(
                1.0 if self.cfg.pair_weight_mode == "uniform" or pair_is_valid else 0.0,
                dtype=torch.float32,
            ),
            "env": torch.tensor(self._env_id(), dtype=torch.long),
            "cf_is_same_instance": torch.tensor(
                self.cfg.counterfactual_mode == "same_instance_background" and pair_is_valid,
                dtype=torch.bool,
            ),
        }

    def _read_rows(self, metadata_path: Path) -> list[dict]:
        wanted = self.SPLIT_ALIASES[self.cfg.split]
        rows = []
        with metadata_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for raw in reader:
                split_value = raw.get("split", raw.get("split_id", ""))
                if split_value not in wanted:
                    try:
                        split_value = int(split_value)
                    except (TypeError, ValueError):
                        pass
                    if split_value not in wanted:
                        continue
                path_value = (
                    raw.get("img_filename")
                    or raw.get("filepath")
                    or raw.get("path")
                    or raw.get("filename")
                )
                if not path_value:
                    raise ValueError("Waterbirds metadata must include an image path column.")
                y_value = raw.get("y", raw.get("label", raw.get("target")))
                style_value = raw.get("place", raw.get("style", raw.get("background")))
                if y_value is None or style_value is None:
                    raise ValueError(
                        "Waterbirds metadata must include y/label and place/style columns."
                    )
                rows.append(
                    {
                        "path": self.root / path_value,
                        "y": int(y_value),
                        "style": int(style_value),
                        "species": Path(path_value).parts[0],
                    }
                )
        if not rows:
            raise ValueError(f"No Waterbirds rows found for split={self.cfg.split}.")
        return rows

    def _build_pair_indices(self) -> tuple[list[int], list[bool]]:
        if self.cfg.counterfactual_mode == "same_species_cross_instance":
            by_species: dict[str, list[int]] = {}
            for idx, row in enumerate(self.rows):
                by_species.setdefault(row["species"], []).append(idx)
            pairs = []
            validity = []
            for idx, row in enumerate(self.rows):
                same_species = [
                    candidate for candidate in by_species[row["species"]] if candidate != idx
                ]
                candidates = [
                    candidate
                    for candidate in same_species
                    if self.rows[candidate]["style"] != row["style"]
                ]
                pair_is_valid = bool(candidates)
                fallback = same_species or [idx]
                selected = candidates if candidates else fallback
                pairs.append(selected[(idx + self.cfg.seed) % len(selected)])
                validity.append(pair_is_valid)
            return pairs, validity

        buckets: dict[tuple[int, int], list[int]] = {}
        same_label: dict[int, list[int]] = {}
        for idx, row in enumerate(self.rows):
            buckets.setdefault((row["y"], row["style"]), []).append(idx)
            same_label.setdefault(row["y"], []).append(idx)
        pairs = []
        for idx, row in enumerate(self.rows):
            candidates = [
                candidate
                for candidate in same_label.get(row["y"], [])
                if self.rows[candidate]["style"] != row["style"]
            ]
            if not candidates and self.cfg.counterfactual_mode == "same_instance_background":
                raise ValueError(
                    f"No same-label, opposite-place donor for label {row['y']} "
                    f"in split {self.cfg.split!r}. Check the Waterbirds metadata."
                )
            if not candidates:
                candidates = same_label.get(row["y"], [idx])
            pair_idx = candidates[(idx + self.cfg.seed) % len(candidates)]
            pairs.append(pair_idx)
        return pairs, [True] * len(pairs)

    def _build_invalid_pair_indices(self) -> list[int]:
        """Choose deterministic content-changing pairs for the validity curve."""

        candidate_cache: dict[tuple[int, int], list[int]] = {}
        for row in self.rows:
            key = (row["y"], row["style"])
            if key in candidate_cache:
                continue
            preferred = [
                candidate
                for candidate, candidate_row in enumerate(self.rows)
                if candidate_row["y"] != row["y"] and candidate_row["style"] != row["style"]
            ]
            candidate_cache[key] = preferred or [
                candidate
                for candidate, candidate_row in enumerate(self.rows)
                if candidate_row["y"] != row["y"]
            ]
        pairs = []
        for idx, row in enumerate(self.rows):
            candidates = candidate_cache[(row["y"], row["style"])]
            if not candidates:
                raise ValueError(
                    "validity contamination requires at least two task labels in every split"
                )
            pairs.append(candidates[(idx + self.cfg.counterfactual_invalid_seed) % len(candidates)])
        return pairs

    def _build_pair_validity(self) -> list[bool]:
        invalid_count = int(round(self.cfg.counterfactual_invalid_fraction * len(self.rows)))
        ranked = []
        for idx, row in enumerate(self.rows):
            relative = row["path"].relative_to(self.root).as_posix()
            digest = hashlib.sha256(
                f"{self.cfg.counterfactual_invalid_seed}:{relative}".encode("utf-8")
            ).digest()
            ranked.append((digest, idx))
        invalid_indices = {idx for _, idx in sorted(ranked)[:invalid_count]}
        return [
            bool(self.base_pair_validity[idx]) and idx not in invalid_indices
            for idx in range(len(self.rows))
        ]

    def _verify_assignment_manifest(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"counterfactual assignment manifest not found: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (
            payload.get("artifact_type")
            != "robustness_extensions_waterbirds_contamination_assignment_v1"
        ):
            raise ValueError(f"unexpected contamination assignment manifest: {path}")
        claimed = payload.get("manifest_canonical_sha256")
        unhashed = dict(payload)
        unhashed.pop("manifest_canonical_sha256", None)
        computed = hashlib.sha256(
            json.dumps(unhashed, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if computed != claimed:
            raise ValueError(f"contamination assignment hash mismatch: {path}")
        if payload.get("split") != self.cfg.split:
            raise ValueError(f"contamination assignment split mismatch: {path}")
        if float(payload.get("invalid_fraction")) != float(
            self.cfg.counterfactual_invalid_fraction
        ):
            raise ValueError(f"contamination assignment fraction mismatch: {path}")
        if int(payload.get("invalid_seed")) != int(self.cfg.counterfactual_invalid_seed):
            raise ValueError(f"contamination assignment seed mismatch: {path}")
        records = payload.get("records", [])
        if len(records) != len(self.rows):
            raise ValueError(f"contamination assignment count mismatch: {path}")
        for idx, record in enumerate(records):
            source = self.rows[idx]
            pair = self.rows[self.pair_indices[idx]]
            expected = {
                "source": source["path"].relative_to(self.root).as_posix(),
                "pair": pair["path"].relative_to(self.root).as_posix(),
                "valid": bool(self.pair_validity[idx]),
                "y": int(source["y"]),
                "style": int(source["style"]),
                "cf_y": int(pair["y"] if not self.pair_validity[idx] else source["y"]),
                "style_cf": int(pair["style"]),
            }
            if record != expected:
                raise ValueError(
                    f"contamination assignment differs at index {idx}: "
                    f"expected={expected}, observed={record}"
                )

    def _open_image(self, path: Path) -> Image.Image:
        if not path.exists():
            raise FileNotFoundError(f"Waterbirds image not found: {path}")
        with Image.open(path) as img:
            return img.convert("RGB").copy()

    def _mask_path(self, image_path: Path) -> Path:
        relative = image_path.relative_to(self.root).with_suffix(".png")
        assert self.segmentation_root is not None
        return self.segmentation_root / relative

    def _load_mask(self, image_path: Path, size: tuple[int, int]) -> Image.Image:
        path = self._mask_path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"CUB segmentation mask not found: {path}")
        with Image.open(path) as mask_file:
            mask = mask_file.convert("L").resize(size, Image.Resampling.NEAREST)
        mask = self._apply_mask_morphology(mask)
        if self.cfg.mask_blur_radius > 0:
            mask = mask.filter(ImageFilter.GaussianBlur(self.cfg.mask_blur_radius))
        return mask

    def _mask_morphology_radius(self, size: tuple[int, int]) -> int:
        if self.cfg.mask_morphology == "none":
            return 0
        return max(
            1,
            int(round(self.cfg.mask_morphology_fraction * min(size))),
        )

    def _apply_mask_morphology(self, mask: Image.Image) -> Image.Image:
        radius = self._mask_morphology_radius(mask.size)
        if radius == 0:
            return mask
        filter_size = 2 * radius + 1
        import numpy as np
        from scipy.ndimage import maximum_filter, minimum_filter

        values = np.asarray(mask, dtype=np.uint8)
        if self.cfg.mask_morphology == "erode":
            filtered = minimum_filter(values, size=filter_size, mode="nearest")
            return Image.fromarray(filtered, mode="L")
        if self.cfg.mask_morphology == "dilate":
            filtered = maximum_filter(values, size=filter_size, mode="nearest")
            return Image.fromarray(filtered, mode="L")
        raise AssertionError(f"unreachable morphology: {self.cfg.mask_morphology}")

    @staticmethod
    def _replace_background(
        foreground_image: Image.Image,
        donor_image: Image.Image,
        mask: Image.Image,
    ) -> Image.Image:
        donor = donor_image.resize(foreground_image.size, Image.Resampling.BILINEAR)
        return Image.composite(foreground_image, donor, mask)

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

        # One deterministic per-sample augmentation is shared by x/x_cf.
        state = random.getstate()
        random.seed(self.cfg.seed * 1_000_003 + idx)
        try:
            top, left, height, width = RandomResizedCrop.get_params(
                x, scale=self.train_crop_scale, ratio=(3.0 / 4.0, 4.0 / 3.0)
            )
            flip = random.random() < 0.5
        finally:
            random.setstate(state)

        def apply(
            image: Image.Image,
            crop: tuple[int, int, int, int],
        ) -> torch.Tensor:
            crop_top, crop_left, crop_height, crop_width = crop
            image = TF.resized_crop(
                image,
                crop_top,
                crop_left,
                crop_height,
                crop_width,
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

        factual_crop = (top, left, height, width)
        counterfactual_crop = factual_crop
        if self.cfg.counterfactual_mode == "same_species_cross_instance":
            mapped_height = max(1, round(height * x_cf.height / x.height))
            mapped_width = max(1, round(width * x_cf.width / x.width))
            mapped_height = min(mapped_height, x_cf.height)
            mapped_width = min(mapped_width, x_cf.width)
            mapped_top = min(
                max(0, round(top * x_cf.height / x.height)),
                x_cf.height - mapped_height,
            )
            mapped_left = min(
                max(0, round(left * x_cf.width / x.width)),
                x_cf.width - mapped_width,
            )
            counterfactual_crop = (
                mapped_top,
                mapped_left,
                mapped_height,
                mapped_width,
            )

        return apply(x, factual_crop), apply(x_cf, counterfactual_crop)

    def _env_id(self) -> int:
        return {"train": 0, "val": 1, "test": 2}.get(self.cfg.split, 3)
