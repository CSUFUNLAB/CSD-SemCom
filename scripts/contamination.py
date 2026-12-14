"""Reconstruct an exact seed-specific Waterbirds training assignment."""

import hashlib
import json

from coupled_semantic_distortion.data.waterbirds import WaterbirdsConfig, WaterbirdsDataset

INVALID_SEED = 20260719


def canonical_hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def assignment_payload(base: dict, level: float, training_seed: int) -> dict:
    data = base["data"]
    dataset = WaterbirdsDataset(
        WaterbirdsConfig(
            split="train",
            root=data["root"],
            image_size=int(data["image_size"]),
            seed=training_seed + 11,
            imagenet_normalize=bool(data["imagenet_normalize"]),
            train_augment=bool(data["train_augment"]),
            counterfactual_mode="same_instance_background",
            segmentation_root=data["segmentation_root"],
            mask_blur_radius=float(data["mask_blur_radius"]),
            counterfactual_invalid_fraction=level,
            counterfactual_invalid_seed=INVALID_SEED,
            counterfactual_invalid_mode="opposite_label_image",
            pair_weight_mode="uniform",
        )
    )
    records = []
    for idx, source in enumerate(dataset.rows):
        pair = dataset.rows[dataset.pair_indices[idx]]
        valid = bool(dataset.pair_validity[idx])
        records.append(
            {
                "source": source["path"].relative_to(dataset.root).as_posix(),
                "pair": pair["path"].relative_to(dataset.root).as_posix(),
                "valid": valid,
                "y": int(source["y"]),
                "style": int(source["style"]),
                "cf_y": int(source["y"] if valid else pair["y"]),
                "style_cf": int(pair["style"]),
            }
        )
    payload = {
        "artifact_type": "robustness_extensions_waterbirds_contamination_assignment_v1",
        # Fixed identifier included in the canonical manifest hash.
        "protocol": "ROBUSTNESS_EXTENSIONS_VIFE_VALIDITY_REAL_INTERVENTION_PROTOCOL.md",
        "split": "train",
        "training_seed": training_seed,
        "dataset_seed": training_seed + 11,
        "invalid_fraction": level,
        "invalid_seed": INVALID_SEED,
        "invalid_mode": "opposite_label_image",
        "count": len(records),
        "invalid_count": sum(not record["valid"] for record in records),
        "records": records,
    }
    payload["manifest_canonical_sha256"] = canonical_hash(payload)
    return payload
