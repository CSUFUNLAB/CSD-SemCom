import json
import hashlib
from pathlib import Path
from typing import Any, Dict

from torch.utils.data import DataLoader, Subset

from .colored_mnist import ColoredMNISTConfig, ColoredMNISTDataset
from .celeba_wilds import CelebAWILDSConfig, CelebAWILDSDataset
from .oxford_pets_dtd import OxfordPetsDTDConfig, OxfordPetsDTDDataset
from .synthetic_shapes import SyntheticShapesConfig, SyntheticShapesDataset
from .waterbirds import WaterbirdsConfig, WaterbirdsDataset


def build_datasets(config: Dict, requested_splits: tuple[str, ...] | None = None):
    requested = requested_splits or ("train", "val", "test")
    unknown = set(requested) - {"train", "val", "test"}
    if unknown:
        raise ValueError(f"Unknown requested data splits: {sorted(unknown)}")
    name = config["data"].get("name", "synthetic_shapes")
    data_cfg = config["data"]
    for split in requested:
        manifest_key = f"{split}_manifest"
        if data_cfg.get("name") == "oxford_pets_dtd" and not data_cfg.get(manifest_key):
            raise ValueError(
                f"Missing {manifest_key}. Supply the prepared Oxford evaluation override with --data-config."
            )
        expected = data_cfg.get(manifest_key + "_sha256")
        if expected is not None:
            manifest_path = Path(data_cfg[manifest_key])
            actual = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            if actual != str(expected).lower():
                raise ValueError(f"{manifest_key} SHA256 mismatch: {manifest_path}")
    seed = int(config.get("seed", 0))
    if name == "colored_mnist":
        common = {
            "root": data_cfg.get("root", "data"),
            "label_noise": float(data_cfg.get("label_noise", 0.25)),
            "download": bool(data_cfg.get("download", True)),
        }
        offsets = {"train": 11, "val": 23, "test": 37}
        return {
            split: ColoredMNISTDataset(
                ColoredMNISTConfig(
                    split=split,
                    spurious_prob=float(
                        data_cfg.get(
                            f"{split}_spurious_prob",
                            0.9 if split != "test" else 0.1,
                        )
                    ),
                    spurious_probs=(
                        data_cfg.get("train_spurious_probs") if split == "train" else None
                    ),
                    seed=seed + offsets[split],
                    **common,
                )
            )
            for split in requested
        }
    if name == "waterbirds":
        common = {
            "root": data_cfg.get("root", "data/waterbirds"),
            "image_size": int(data_cfg.get("image_size", 224)),
            "imagenet_normalize": bool(data_cfg.get("imagenet_normalize", False)),
            "train_augment": bool(data_cfg.get("train_augment", False)),
            "segmentation_root": data_cfg.get("segmentation_root"),
            "counterfactual_invalid_seed": int(
                data_cfg.get("counterfactual_invalid_seed", 20260719)
            ),
            "counterfactual_invalid_mode": str(
                data_cfg.get("counterfactual_invalid_mode", "opposite_label_image")
            ),
        }
        return {
            split: WaterbirdsDataset(
                WaterbirdsConfig(
                    split=split,
                    seed=seed + offset,
                    counterfactual_mode=str(
                        data_cfg.get(
                            f"{split}_counterfactual_mode",
                            data_cfg.get("counterfactual_mode", "matched_pair"),
                        )
                    ),
                    mask_blur_radius=float(
                        data_cfg.get(
                            f"{split}_mask_blur_radius",
                            data_cfg.get("mask_blur_radius", 1.0),
                        )
                    ),
                    mask_morphology=str(
                        data_cfg.get(
                            f"{split}_mask_morphology",
                            data_cfg.get("mask_morphology", "none"),
                        )
                    ),
                    mask_morphology_fraction=float(
                        data_cfg.get(
                            f"{split}_mask_morphology_fraction",
                            data_cfg.get("mask_morphology_fraction", 0.0),
                        )
                    ),
                    counterfactual_invalid_fraction=float(
                        data_cfg.get(
                            f"{split}_counterfactual_invalid_fraction",
                            data_cfg.get("counterfactual_invalid_fraction", 0.0),
                        )
                    ),
                    pair_weight_mode=str(
                        data_cfg.get(
                            f"{split}_pair_weight_mode",
                            data_cfg.get("pair_weight_mode", "uniform"),
                        )
                    ),
                    counterfactual_assignment_manifest=data_cfg.get(
                        f"{split}_counterfactual_assignment_manifest"
                    ),
                    **common,
                )
            )
            for split, offset in (("train", 11), ("val", 23), ("test", 37))
            if split in requested
        }
    if name == "celeba_wilds":
        factual_only_splits_raw = data_cfg.get("factual_only_splits", [])
        if not isinstance(factual_only_splits_raw, list):
            raise ValueError("data.factual_only_splits must be a list")
        factual_only_splits = {str(value) for value in factual_only_splits_raw}
        unknown_factual_splits = factual_only_splits - {"train", "val", "test"}
        if unknown_factual_splits:
            raise ValueError(
                "Unknown data.factual_only_splits entries: " f"{sorted(unknown_factual_splits)}"
            )
        common = {
            "root": data_cfg.get("root", "data"),
            "image_size": int(data_cfg.get("image_size", 224)),
            "imagenet_normalize": bool(data_cfg.get("imagenet_normalize", True)),
            "train_augment": bool(data_cfg.get("train_augment", True)),
        }
        return {
            split: CelebAWILDSDataset(
                CelebAWILDSConfig(
                    split=split,
                    seed=seed + offset,
                    include_counterfactual=split not in factual_only_splits,
                    **common,
                )
            )
            for split, offset in (("train", 11), ("val", 23), ("test", 37))
            if split in requested
        }
    if name == "oxford_pets_dtd":
        common = {
            "image_size": int(data_cfg.get("image_size", 224)),
            "imagenet_normalize": bool(data_cfg.get("imagenet_normalize", True)),
            "train_augment": bool(data_cfg.get("train_augment", True)),
        }
        return {
            split: OxfordPetsDTDDataset(
                OxfordPetsDTDConfig(
                    split=split,
                    manifest_path=str(data_cfg[f"{split}_manifest"]),
                    seed=seed + offset,
                    **common,
                )
            )
            for split, offset in (("train", 11), ("val", 23), ("test", 37))
            if split in requested
        }
    if name != "synthetic_shapes":
        raise ValueError(f"Unknown dataset: {name}")

    common = {
        "image_size": int(data_cfg["image_size"]),
        "num_classes": int(data_cfg["num_classes"]),
        "num_styles": (
            int(data_cfg["num_styles"]) if data_cfg.get("num_styles") is not None else None
        ),
        "noise_std": float(data_cfg.get("noise_std", 0.05)),
        "difficulty": data_cfg.get("difficulty", "easy"),
        "render_mode": data_cfg.get("render_mode", "full"),
        "shape_alpha": float(data_cfg.get("shape_alpha", 0.45)),
        "occlusion_prob": float(data_cfg.get("occlusion_prob", 0.70)),
        "style_strength": float(data_cfg.get("style_strength", 1.0)),
        "texture_strength": float(data_cfg.get("texture_strength", 1.0)),
        "background_noise_std": float(data_cfg.get("background_noise_std", 0.015)),
        "shape_value_min": float(data_cfg.get("shape_value_min", 0.32)),
        "shape_value_max": float(data_cfg.get("shape_value_max", 0.48)),
        "paired_render_noise": bool(data_cfg.get("paired_render_noise", False)),
    }

    def split_value(split: str, key: str, default: Any) -> Any:
        return data_cfg.get(f"{split}_{key}", data_cfg.get(key, default))

    def split_style_args(split: str) -> Dict[str, Any]:
        style_shift = int(split_value(split, "style_shift", 1))
        return {
            "style_policy": str(split_value(split, "style_policy", "random_nonmatching")),
            "style_shift": style_shift,
            "cf_style_policy": str(split_value(split, "cf_style_policy", "random")),
            "cf_style_shift": int(split_value(split, "cf_style_shift", style_shift)),
        }

    offsets = {"train": 11, "val": 23, "test": 37}
    return {
        split: SyntheticShapesDataset(
            SyntheticShapesConfig(
                split=split,
                size=int(data_cfg[f"{split}_size"]),
                spurious_prob=float(data_cfg[f"{split}_spurious_prob"]),
                seed=seed + offsets[split],
                **split_style_args(split),
                **common,
            )
        )
        for split in requested
    }


def build_loaders(config: Dict, requested_splits: tuple[str, ...] | None = None):
    datasets = build_datasets(config, requested_splits=requested_splits)
    data_cfg = config["data"]
    subset_manifest_path = data_cfg.get("train_subset_manifest_path")
    if subset_manifest_path is not None and "train" in datasets:
        subset_key = str(data_cfg.get("train_subset_key", "indices"))
        manifest_path = Path(subset_manifest_path)
        if not manifest_path.is_file():
            raise FileNotFoundError(f"train subset manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("artifact_type") != "standalone_baselines_afr_train_split_v1":
            raise ValueError(f"unexpected train subset artifact type: {manifest_path}")
        if (
            manifest.get("split") != "train"
            or manifest.get("test_accessed") is not False
            or manifest.get("train_group_labels_used") is not False
        ):
            raise ValueError(
                "train subset manifest must be train-only, test-quarantined, "
                "and independent of training group labels"
            )
        full_size = len(datasets["train"])
        if int(manifest.get("total_examples", -1)) != full_size:
            raise ValueError(
                "train subset manifest size mismatch: "
                f"expected {full_size}, got {manifest.get('total_examples')}"
            )
        indices = manifest.get(subset_key)
        if not isinstance(indices, list) or not indices:
            raise ValueError(f"train subset manifest field {subset_key!r} must be a non-empty list")
        normalized = [int(index) for index in indices]
        if len(normalized) != len(set(normalized)):
            raise ValueError("train subset indices must be unique")
        if min(normalized) < 0 or max(normalized) >= full_size:
            raise ValueError("train subset index lies outside the full train split")
        datasets["train"] = Subset(datasets["train"], normalized)
    batch_size = int(data_cfg.get("batch_size", 128))
    num_workers = int(data_cfg.get("num_workers", 0))
    pin_memory = bool(data_cfg.get("pin_memory", False))
    persistent_workers = (
        bool(data_cfg.get("persistent_workers", num_workers > 0)) if num_workers > 0 else False
    )
    loaders = {
        split: DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )
        for split, ds in datasets.items()
    }
    return loaders
