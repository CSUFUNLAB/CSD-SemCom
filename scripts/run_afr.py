#!/usr/bin/env python3
"""Run the two-stage, test-quarantined StandaloneBaselines AFR adaptation."""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coupled_semantic_distortion.baselines.afr import (  # noqa: E402
    automatic_feature_reweighting,
    validate_train_split,
)
from coupled_semantic_distortion.channels.factory import build_channel  # noqa: E402
from coupled_semantic_distortion.data.factory import build_datasets, build_loaders  # noqa: E402
from coupled_semantic_distortion.engine.checkpoint_selection import (  # noqa: E402
    is_lexicographic_better,
    lexicographic_metadata,
)
from coupled_semantic_distortion.engine.evaluator import evaluate  # noqa: E402
from coupled_semantic_distortion.engine.trainer import Trainer  # noqa: E402
from coupled_semantic_distortion.models.system import build_model  # noqa: E402
from coupled_semantic_distortion.utils.config import (
    load_json_config,
    save_json_config,
)  # noqa: E402
from coupled_semantic_distortion.utils.experiment import (  # noqa: E402
    append_jsonl,
    collect_run_metadata,
    finalize_run_metadata,
    sha256_file,
    to_jsonable,
    write_json,
)
from coupled_semantic_distortion.utils.seed import resolve_device, seed_everything  # noqa: E402


def resolve_root_path(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def load_split_manifest(path: Path, total_examples: int) -> tuple[dict, list[int], list[int]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    erm_indices, reweight_indices = validate_train_split(manifest, total_examples)
    return manifest, erm_indices, reweight_indices


@torch.no_grad()
def extract_reweight_features(
    model: nn.Module,
    channel: nn.Module,
    loader: DataLoader,
    device: str,
    channel_noise_seed: int,
    expected_indices: list[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract task-head features and frozen logits under one bound AWGN draw."""

    model.eval()
    cpu_generator = torch.Generator(device="cpu")
    cpu_generator.manual_seed(int(channel_noise_seed))
    features: list[torch.Tensor] = []
    logits: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    sample_indices: list[torch.Tensor] = []
    channel_dim = int(model.channel_encoder.net[-1].out_features)
    for batch in loader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        standard_noise = torch.randn(
            (x.shape[0], channel_dim),
            generator=cpu_generator,
            dtype=x.dtype,
        ).to(device)
        out = model(
            x,
            channel,
            sample=False,
            channel_standard_noise=standard_noise,
        )
        hidden = model.task_head.hidden_features(out["z_hat"])
        hidden = hidden * model.task_head.feature_mask
        features.append(hidden.detach().cpu())
        logits.append(model.task_head.final_linear(hidden).detach().cpu())
        targets.append(y.detach().cpu())
        if "sample_index" not in batch:
            raise KeyError("AFR requires stable sample_index values")
        sample_indices.append(batch["sample_index"].detach().cpu())
    observed_indices = torch.cat(sample_indices).to(dtype=torch.long)
    expected = torch.tensor(expected_indices, dtype=torch.long)
    if not torch.equal(observed_indices, expected):
        raise RuntimeError("AFR reweight feature order does not match the frozen split")
    return (
        torch.cat(features),
        torch.cat(logits),
        torch.cat(targets).to(dtype=torch.long),
        observed_indices,
    )


def fixed_validation_metrics(
    model: nn.Module,
    channel: nn.Module,
    loader: DataLoader,
    device: str,
    seed: int,
) -> dict[str, Any]:
    """Evaluate each candidate head using the same validation channel draws."""

    devices = []
    if torch.device(device).type == "cuda":
        devices = [torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devices):
        seed_everything(int(seed))
        return evaluate(model, channel, loader, device)


def save_checkpoint(
    path: Path,
    epoch: int,
    config: dict,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    summary: dict,
    git_commit: str | None,
    config_sha256: str,
    stage1_checkpoint: Path,
) -> None:
    torch.save(
        {
            "epoch": int(epoch),
            "config": config,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "summary": summary,
            "provenance": {
                "git_commit": git_commit,
                "config_sha256": config_sha256,
                "stage1_checkpoint": str(stage1_checkpoint),
                "stage1_checkpoint_sha256": sha256_file(stage1_checkpoint),
            },
        },
        path,
    )


def run_refit(config: dict) -> None:
    started = time.perf_counter()
    status = "failed"
    output_dir = resolve_root_path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=False)
    config_path = output_dir / "config.json"
    metadata_path = output_dir / "metadata.json"
    save_json_config(config, str(config_path))
    metadata = collect_run_metadata(ROOT)
    write_json(metadata_path, metadata)
    try:
        if config.get("train", {}).get("final_test_after_freeze") is not False:
            raise ValueError("StandaloneBaselines AFR must remain test-quarantined during training")
        afr_cfg = config["afr"]
        if afr_cfg.get("source_official_commit") != "b34b6cd17cf920cd34a298c7801ca76a7b9db613":
            raise ValueError("AFR official source commit is not frozen")
        split_path = resolve_root_path(afr_cfg["split_manifest_path"])
        stage1_checkpoint = resolve_root_path(afr_cfg["stage1_checkpoint"])
        stage1_summary_path = stage1_checkpoint.parent / "summary.json"
        stage1_metadata_path = stage1_checkpoint.parent / "metadata.json"
        if not stage1_checkpoint.is_file():
            raise FileNotFoundError(stage1_checkpoint)
        stage1_metadata = json.loads(stage1_metadata_path.read_text(encoding="utf-8"))
        stage1_summary = json.loads(stage1_summary_path.read_text(encoding="utf-8"))
        if stage1_metadata.get("status") != "complete":
            raise RuntimeError("AFR stage-1 parent is incomplete")
        if stage1_summary.get("final_test_after_freeze") is not False or stage1_summary.get(
            "final_evaluations"
        ):
            raise RuntimeError("AFR stage-1 parent violated test quarantine")

        data_config = copy.deepcopy(config)
        data_config["data"].pop("train_subset_manifest_path", None)
        data_config["data"].pop("train_subset_key", None)
        data_config["data"]["train_augment"] = False
        datasets = build_datasets(data_config, requested_splits=("train", "val"))
        manifest, erm_indices, reweight_indices = load_split_manifest(
            split_path, len(datasets["train"])
        )
        if len(erm_indices) != int(manifest["erm_count"]):
            raise RuntimeError("AFR ERM partition count mismatch")
        data_cfg = config["data"]
        reweight_loader = DataLoader(
            Subset(datasets["train"], reweight_indices),
            batch_size=int(afr_cfg.get("feature_batch_size", 128)),
            shuffle=False,
            num_workers=int(data_cfg.get("num_workers", 0)),
            pin_memory=bool(data_cfg.get("pin_memory", False)),
            persistent_workers=bool(data_cfg.get("persistent_workers", False))
            and int(data_cfg.get("num_workers", 0)) > 0,
        )
        validation_config = copy.deepcopy(data_config)
        validation_config["data"]["train_augment"] = False
        val_loader = build_loaders(validation_config, requested_splits=("val",))["val"]

        seed_everything(int(config["seed"]))
        device = resolve_device(config.get("device", "auto"))
        channel = build_channel(config).to(device)
        model = build_model(config).to(device)
        checkpoint = torch.load(stage1_checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        for parameter in model.parameters():
            parameter.requires_grad = False
        model.task_head.final_linear.weight.requires_grad = True
        model.task_head.final_linear.bias.requires_grad = True

        features, base_logits, targets, sample_indices = extract_reweight_features(
            model,
            channel,
            reweight_loader,
            device,
            channel_noise_seed=int(afr_cfg["reweight_channel_noise_seed"]),
            expected_indices=reweight_indices,
        )
        weights = automatic_feature_reweighting(
            base_logits,
            targets,
            gamma=float(afr_cfg["gamma"]),
            rebalance_classes=bool(afr_cfg.get("rebalance_classes", True)),
        )
        evidence_path = output_dir / "afr_reweight_artifact.pt"
        torch.save(
            {
                "artifact_type": "standalone_baselines_afr_reweight_artifact_v1",
                "split": "train_reweight",
                "test_accessed": False,
                "train_group_labels_used": False,
                "split_manifest": str(split_path),
                "split_manifest_sha256": sha256_file(split_path),
                "stage1_checkpoint": str(stage1_checkpoint),
                "stage1_checkpoint_sha256": sha256_file(stage1_checkpoint),
                "gamma": float(afr_cfg["gamma"]),
                "rebalance_classes": bool(afr_cfg.get("rebalance_classes", True)),
                "sample_indices": sample_indices,
                "base_logits": base_logits,
                "targets": targets,
                "weights": weights,
            },
            evidence_path,
        )

        features = features.to(device)
        targets = targets.to(device)
        weights = weights.to(device)
        initial_weight = model.task_head.final_linear.weight.detach().clone()
        initial_bias = model.task_head.final_linear.bias.detach().clone()
        optimizer = torch.optim.SGD(
            model.task_head.final_linear.parameters(),
            lr=float(afr_cfg["lr"]),
            momentum=float(afr_cfg.get("momentum", 0.0)),
            weight_decay=0.0,
        )
        epochs = int(afr_cfg["epochs"])
        eval_every = int(afr_cfg["eval_every"])
        if epochs <= 0 or eval_every <= 0:
            raise ValueError("AFR epochs and eval_every must be positive")
        best_summary: dict[str, Any] | None = None
        best_epoch = 0
        last_summary: dict[str, Any] = {}
        config_sha256 = sha256_file(config_path)
        for epoch in range(1, epochs + 1):
            model.task_head.final_linear.train()
            optimizer.zero_grad()
            logits = model.task_head.final_linear(features)
            per_example = F.cross_entropy(logits, targets, reduction="none")
            weighted_loss = (weights * per_example).sum()
            regularizer = (model.task_head.final_linear.weight - initial_weight).pow(2).sum() + (
                model.task_head.final_linear.bias - initial_bias
            ).pow(2).sum()
            loss = weighted_loss + float(afr_cfg.get("reg_coeff", 0.0)) * regularizer
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite AFR refit loss")
            loss.backward()
            grad_norm = float(afr_cfg.get("grad_norm", 1.0))
            if grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.task_head.final_linear.parameters(), grad_norm)
            optimizer.step()
            if epoch % eval_every != 0 and epoch != epochs:
                continue
            val_metrics = fixed_validation_metrics(
                model,
                channel,
                val_loader,
                device,
                seed=int(afr_cfg["validation_channel_noise_seed"]),
            )
            train_cfg = config["train"]
            val_score = (
                float(train_cfg.get("val_score_acc_weight", 1.0)) * float(val_metrics["acc"])
                + float(train_cfg.get("val_score_worst_group_weight", 0.5))
                * float(val_metrics["worst_group_acc"])
                - float(train_cfg.get("val_score_cf_csd_weight", 0.0))
                * float(val_metrics["cf_csd"])
            )
            summary = {
                "epoch": epoch,
                "train_loss": float(loss.detach().item()),
                "train_weighted_cross_entropy": float(weighted_loss.detach().item()),
                "train_regularizer": float(regularizer.detach().item()),
                "train_acc": float((logits.argmax(dim=-1) == targets).float().mean().item()),
                "val_score": val_score,
                **{f"val_{key}": value for key, value in val_metrics.items()},
            }
            summary.update(lexicographic_metadata(summary))
            if not all(
                math.isfinite(float(summary[field]))
                for field in ("train_loss", "val_score", "val_acc", "val_worst_group_acc")
            ):
                raise RuntimeError("non-finite AFR train/validation metric")
            last_summary = summary
            append_jsonl(output_dir / "metrics.jsonl", to_jsonable(summary))
            save_checkpoint(
                output_dir / "last.pt",
                epoch,
                config,
                model,
                optimizer,
                summary,
                metadata.get("git_commit"),
                config_sha256,
                stage1_checkpoint,
            )
            if is_lexicographic_better(summary, best_summary):
                best_summary = copy.deepcopy(summary)
                best_epoch = epoch
                save_checkpoint(
                    output_dir / "best.pt",
                    epoch,
                    config,
                    model,
                    optimizer,
                    summary,
                    metadata.get("git_commit"),
                    config_sha256,
                    stage1_checkpoint,
                )
            write_json(
                output_dir / "summary.json",
                to_jsonable(
                    {
                        "summary_semantics_version": "standalone_baselines_afr_validation_only_v1",
                        "experiment_name": config["experiment_name"],
                        "seed": config["seed"],
                        "output_dir": config["output_dir"],
                        "epoch": epoch,
                        "best_epoch": best_epoch,
                        "best_metric": (
                            best_summary["val_score"] if best_summary is not None else None
                        ),
                        "checkpoint_selection": "validation_only_lexicographic_v1",
                        "final_test_after_freeze": False,
                        "loaded_splits": ["train", "val"],
                        "best_summary": best_summary or {},
                        "last_summary": last_summary,
                        "best_final_summary": {},
                        "last_final_summary": {},
                        "final_evaluations": {},
                        "afr": {
                            "gamma": float(afr_cfg["gamma"]),
                            "reweight_examples": len(reweight_indices),
                            "stage1_examples": len(erm_indices),
                            "split_manifest": str(split_path),
                            "split_manifest_sha256": sha256_file(split_path),
                            "stage1_checkpoint": str(stage1_checkpoint),
                            "stage1_checkpoint_sha256": sha256_file(stage1_checkpoint),
                            "reweight_artifact": str(evidence_path),
                            "reweight_artifact_sha256": sha256_file(evidence_path),
                            "weight_min": float(weights.min().item()),
                            "weight_max": float(weights.max().item()),
                            "weight_sum": float(weights.sum().item()),
                            "train_group_labels_used": False,
                            "test_accessed": False,
                        },
                        "config": config,
                    }
                ),
            )
            print(
                f"afr_epoch={epoch} loss={loss.item():.6f} "
                f"val_acc={val_metrics['acc']:.4f} "
                f"val_wg={val_metrics['worst_group_acc']:.4f}",
                flush=True,
            )
        if best_summary is None:
            raise RuntimeError("AFR produced no validation checkpoint")
        status = "complete"
    finally:
        finalize_run_metadata(
            metadata_path,
            started,
            [
                config_path,
                output_dir / "metrics.jsonl",
                output_dir / "summary.json",
                output_dir / "best.pt",
                output_dir / "last.pt",
                output_dir / "afr_reweight_artifact.pt",
            ],
            status=status,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config_path = resolve_root_path(args.config)
    config = load_json_config(str(config_path))
    stage1_config_path = resolve_root_path(config["afr"]["stage1_config"])
    stage1_config = load_json_config(str(stage1_config_path))
    expected_stage1 = resolve_root_path(config["afr"]["stage1_checkpoint"])
    if expected_stage1 != resolve_root_path(stage1_config["output_dir"]) / "last.pt":
        raise ValueError("AFR stage1 config/checkpoint paths are inconsistent")
    if expected_stage1.exists() or resolve_root_path(config["output_dir"]).exists():
        raise FileExistsError("refusing to overwrite an existing AFR stage")
    Trainer(stage1_config).train()
    run_refit(config)


if __name__ == "__main__":
    main()
