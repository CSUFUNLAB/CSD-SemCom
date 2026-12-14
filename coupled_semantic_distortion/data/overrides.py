from __future__ import annotations

import copy
from typing import Any, Dict


NATIVE_SUPPORT_OVERRIDE_KEYS = {
    "train_manifest",
    "val_manifest",
    "test_manifest",
    "train_manifest_sha256",
    "val_manifest_sha256",
    "test_manifest_sha256",
    "train_size",
    "val_size",
    "test_size",
    "train_spurious_prob",
    "val_spurious_prob",
    "test_spurious_prob",
    "style_policy",
    "train_style_policy",
    "val_style_policy",
    "test_style_policy",
    "style_shift",
    "train_style_shift",
    "val_style_shift",
    "test_style_shift",
    "cf_style_policy",
    "train_cf_style_policy",
    "val_cf_style_policy",
    "test_cf_style_policy",
    "cf_style_shift",
    "train_cf_style_shift",
    "val_cf_style_shift",
    "test_cf_style_shift",
}

BASE_TO_SPLIT_KEYS = {
    "style_policy": ["train_style_policy", "val_style_policy", "test_style_policy"],
    "style_shift": ["train_style_shift", "val_style_shift", "test_style_shift"],
    "cf_style_policy": [
        "train_cf_style_policy",
        "val_cf_style_policy",
        "test_cf_style_policy",
    ],
    "cf_style_shift": [
        "train_cf_style_shift",
        "val_cf_style_shift",
        "test_cf_style_shift",
    ],
}


def _data_section(config_or_data: Dict[str, Any]) -> Dict[str, Any]:
    data = config_or_data.get("data", config_or_data)
    if not isinstance(data, dict):
        raise ValueError("Data override must be a JSON object or contain a data object.")
    return data


def apply_data_override(
    checkpoint_config: Dict[str, Any],
    override_config: Dict[str, Any],
    mode: str = "native_support",
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Apply an auditable external-data override.

    native_support preserves the checkpoint renderer and only replaces the
    planned label/style support fields. cross_render_stress intentionally
    replaces the whole data section and is labelled separately.
    """

    config = copy.deepcopy(checkpoint_config)
    checkpoint_data = config.get("data", {})
    override_data = _data_section(override_config)
    checkpoint_classes = int(checkpoint_data.get("num_classes", 0))
    override_classes = int(override_data.get("num_classes", checkpoint_classes))
    if checkpoint_classes and override_classes != checkpoint_classes:
        raise ValueError(
            f"num_classes mismatch: checkpoint={checkpoint_classes}, override={override_classes}"
        )
    checkpoint_styles = int(checkpoint_data.get("num_styles", 0) or 0)
    override_styles = int(override_data.get("num_styles", checkpoint_styles) or 0)
    if checkpoint_styles and override_styles and override_styles != checkpoint_styles:
        raise ValueError(
            f"num_styles mismatch: checkpoint={checkpoint_styles}, override={override_styles}"
        )

    checkpoint_render = checkpoint_data.get("render_mode")
    override_render = override_data.get("render_mode")
    normalized_mode = str(mode).lower()
    if normalized_mode == "native_support":
        overridden_keys = sorted(NATIVE_SUPPORT_OVERRIDE_KEYS.intersection(override_data))
        effective_data = copy.deepcopy(checkpoint_data)
        cleared_checkpoint_keys = []
        # A replacement manifest must never inherit the old file's digest.
        for split in ("train", "val", "test"):
            key = f"{split}_manifest"
            digest_key = key + "_sha256"
            if key in override_data and digest_key not in override_data:
                if digest_key in effective_data:
                    effective_data.pop(digest_key)
                    cleared_checkpoint_keys.append(digest_key)
        for base_key, split_keys in BASE_TO_SPLIT_KEYS.items():
            if base_key not in override_data:
                continue
            for split_key in split_keys:
                if split_key not in override_data and split_key in effective_data:
                    effective_data.pop(split_key)
                    cleared_checkpoint_keys.append(split_key)
        for key in overridden_keys:
            effective_data[key] = copy.deepcopy(override_data[key])
        config["data"] = effective_data
        semantics = "native_support_v1"
    elif normalized_mode == "cross_render_stress":
        config["data"] = copy.deepcopy(override_data)
        overridden_keys = sorted(override_data)
        cleared_checkpoint_keys = []
        semantics = "cross_render_stress_v1"
    else:
        raise ValueError(
            f"Unknown data override mode: {mode}. Use native_support or cross_render_stress."
        )

    metadata = {
        "data_override_mode": semantics,
        "checkpoint_render_mode": checkpoint_render,
        "override_render_mode": override_render,
        "effective_render_mode": config.get("data", {}).get("render_mode"),
        "overridden_keys": overridden_keys,
        "cleared_checkpoint_keys": sorted(cleared_checkpoint_keys),
    }
    return config, metadata
