"""Evaluate a trusted checkpoint with an explicit channel draw and record its provenance."""

import re
import argparse
import json
import hashlib
from numbers import Number
from pathlib import Path

import torch

from coupled_semantic_distortion.channels.factory import apply_snr_override, build_channel
from coupled_semantic_distortion.data.factory import build_loaders
from coupled_semantic_distortion.data.overrides import apply_data_override
from coupled_semantic_distortion.engine.evaluator import evaluate
from coupled_semantic_distortion.models.system import build_model
from coupled_semantic_distortion.utils.config import load_json_config
from coupled_semantic_distortion.utils.experiment import (
    sha256_file,
    to_jsonable,
    utc_now_iso,
    write_json_artifact,
)
from coupled_semantic_distortion.utils.seed import resolve_device, seed_everything


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Coupled Semantic Distortion checkpoints."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint .pt file.")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument(
        "--snr-db", type=float, default=None, help="Override channel SNR if supported."
    )
    parser.add_argument(
        "--channel-noise-seed",
        type=int,
        default=None,
        help="Seed only the post-loader evaluation randomness, e.g. AWGN draws.",
    )
    parser.add_argument(
        "--data-config",
        default=None,
        help="Optional JSON config supplying native support or explicit cross-render data.",
    )
    parser.add_argument(
        "--data-override-mode",
        default="native_support",
        choices=["native_support", "cross_render_stress"],
        help="Preserve checkpoint rendering by default; cross-render stress must be explicit.",
    )
    parser.add_argument("--device", default=None, help="Override evaluation device.")
    parser.add_argument("--out", default=None, help="Optional JSON output path.")
    args = parser.parse_args()
    if args.data_config:
        args.data_config = str(Path(args.data_config).resolve())
    if not args.data_config and args.data_override_mode != "native_support":
        parser.error("--data-override-mode requires --data-config")

    checkpoint_path = Path(args.checkpoint)
    checkpoint_sha256 = sha256_file(checkpoint_path)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = ckpt["config"]
    checkpoint_config_sha256 = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    # A post-hoc classifier inherits the backbone configuration. Keep its own
    # method identity so that aggregation cannot silently mix it with the base.
    method_id = config.get("method", {}).get("id")
    if "dfr" in ckpt:
        method_id = "dfr"
    else:
        method_id = config.get("recent_baselines_posthoc", {}).get("method", method_id)
    condition_id = re.sub(r"seed[0-9]+", "seed", config.get("experiment_name", ""))
    invalid_fraction = config["data"].get("train_counterfactual_invalid_fraction")
    evaluation_metadata = {
        "data_override_mode": "checkpoint_native_v1",
        "checkpoint_render_mode": config.get("data", {}).get("render_mode"),
        "override_render_mode": None,
        "effective_render_mode": config.get("data", {}).get("render_mode"),
        "overridden_keys": [],
        "cleared_checkpoint_keys": [],
    }
    if args.data_config:
        override = load_json_config(args.data_config)
        config, evaluation_metadata = apply_data_override(
            config,
            override,
            mode=args.data_override_mode,
        )
        evaluation_metadata["data_config"] = args.data_config
    seed_everything(int(config.get("seed", 0)))
    device = resolve_device(args.device or config.get("device", "auto"))
    apply_snr_override(config, args.snr_db)
    # External evaluation should construct only the requested split.  Besides
    # reducing unnecessary I/O, this is required for test-manifest quarantine:
    # a train/validation checkpoint need not contain a test path until a frozen
    # evaluation authorization supplies it explicitly.
    loaders = build_loaders(config, requested_splits=(args.split,))
    channel = build_channel(config).to(device)
    model = build_model(config).to(device)
    model.load_state_dict(ckpt["model"])
    if args.channel_noise_seed is not None:
        seed_everything(int(args.channel_noise_seed))
    metrics = evaluate(model, channel, loaders[args.split], device)
    print(f"checkpoint={args.checkpoint}")
    print(f"split={args.split}")
    if args.data_config:
        print(f"data_config={args.data_config}")
        print(f"data_override_mode={evaluation_metadata['data_override_mode']}")
        print(f"effective_render_mode={evaluation_metadata['effective_render_mode']}")
    for key, value in metrics.items():
        if isinstance(value, Number) and not isinstance(value, bool):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {json.dumps(to_jsonable(value), ensure_ascii=False)}")
    if args.out:
        checkpoint_git_commit = ckpt.get("provenance", {}).get("git_commit")
        write_json_artifact(
            args.out,
            to_jsonable(
                {
                    "artifact_type": "external_evaluation_v2",
                    "created_utc": utc_now_iso(),
                    "checkpoint": str(checkpoint_path),
                    "checkpoint_sha256": checkpoint_sha256,
                    "checkpoint_config_sha256": checkpoint_config_sha256,
                    "checkpoint_git_commit": checkpoint_git_commit,
                    "split": args.split,
                    "snr_db": args.snr_db,
                    "dataset": config["data"].get("name", "synthetic_shapes"),
                    "method_id": method_id,
                    "condition_id": condition_id,
                    "invalid_fraction": invalid_fraction,
                    "effective_channel": config.get("channel", {}),
                    "effective_device": str(device),
                    "data_seed": int(config.get("seed", 0)),
                    "channel_noise_seed": args.channel_noise_seed,
                    "seed_policy": (
                        "checkpoint_data_seed_plus_post_loader_channel_noise_seed_v1"
                        if args.channel_noise_seed is not None
                        else "checkpoint_seed_for_data_and_channel_v1"
                    ),
                    "data_config": args.data_config,
                    "data_config_sha256": (
                        sha256_file(args.data_config) if args.data_config else None
                    ),
                    "evaluation_manifest_sha256": (
                        sha256_file(config["data"][args.split + "_manifest"])
                        if args.split + "_manifest" in config.get("data", {})
                        else None
                    ),
                    "evaluation_metadata": evaluation_metadata,
                    "metrics": metrics,
                }
            ),
            git_commit=checkpoint_git_commit,
        )


if __name__ == "__main__":
    main()
