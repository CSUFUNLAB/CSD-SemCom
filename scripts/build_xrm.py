#!/usr/bin/env python
"""Build train-only XRM artifacts for MAT and XRM+GroupDRO adaptations."""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coupled_semantic_distortion.data.factory import build_datasets
from coupled_semantic_distortion.utils.config import load_json_config
from coupled_semantic_distortion.utils.experiment import (
    collect_run_metadata,
    sha256_file,
    to_jsonable,
    utc_now_iso,
    write_json,
)
from coupled_semantic_distortion.utils.metrics import group_accuracy
from coupled_semantic_distortion.utils.seed import resolve_device, seed_everything


class TwinLinear(nn.Module):
    """Two independent zero-initialized heads matching the official XRM setup."""

    def __init__(self, feature_dim: int, num_classes: int):
        super().__init__()
        self.head_a = nn.Linear(feature_dim, num_classes)
        self.head_b = nn.Linear(feature_dim, num_classes)
        nn.init.zeros_(self.head_a.weight)
        nn.init.zeros_(self.head_a.bias)
        nn.init.zeros_(self.head_b.weight)
        nn.init.zeros_(self.head_b.bias)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.head_a(features), self.head_b(features)


def tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()


@torch.no_grad()
def extract_imagenet_resnet18_features(
    dataset,
    device: str,
    batch_size: int,
    num_workers: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from torchvision.models import ResNet18_Weights, resnet18

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Identity()
    model.to(device).eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.device(device).type == "cuda",
    )
    features = torch.empty(len(dataset), 512, dtype=torch.float32)
    labels = torch.empty(len(dataset), dtype=torch.long)
    styles = torch.empty(len(dataset), dtype=torch.long)
    seen = torch.zeros(len(dataset), dtype=torch.bool)
    for batch in loader:
        indices = batch["sample_index"].long()
        features[indices] = model(batch["x"].to(device)).detach().cpu()
        labels[indices] = batch["y"].long()
        styles[indices] = batch["style"].long()
        seen[indices] = True
    if not seen.all():
        raise RuntimeError("feature extraction did not cover every split-local index")
    return features, labels, styles


def _class_balanced_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    return torch.stack(
        [
            F.cross_entropy(logits[labels.eq(class_id)], labels[labels.eq(class_id)])
            for class_id in torch.unique(labels)
        ]
    ).sum()


def train_xrm_heads(
    features: torch.Tensor,
    labels: torch.Tensor,
    *,
    num_classes: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    steps: int,
    seed: int,
    device: str,
) -> dict:
    """Train XRM twin heads without group labels and return aligned logits."""

    if features.ndim != 2 or labels.shape != (features.shape[0],):
        raise ValueError("features/labels shapes are inconsistent")
    if torch.unique(labels).numel() != num_classes:
        raise ValueError("XRM training features must contain every class")
    if steps < 1 or batch_size < num_classes:
        raise ValueError("XRM requires positive steps and a class-capable batch")

    seed_everything(seed)
    assignments = torch.randint(
        0,
        2,
        (len(labels), 1),
        generator=torch.Generator().manual_seed(seed + 917),
        dtype=torch.float32,
    )
    dynamic_labels = labels.clone()
    twin = TwinLinear(features.shape[1], num_classes).to(device)
    optimizer = torch.optim.SGD(
        twin.parameters(),
        lr=lr,
        momentum=0.9,
        weight_decay=weight_decay,
    )
    loader = DataLoader(
        TensorDataset(
            torch.arange(len(labels), dtype=torch.long),
            features,
        ),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed + 101),
    )
    iterator = iter(loader)
    last_loss = float("nan")
    for _ in range(steps):
        try:
            indices, batch_features = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            indices, batch_features = next(iterator)
        batch_features = batch_features.to(device)
        batch_labels = dynamic_labels[indices].to(device)
        assignment = assignments[indices].to(device)
        pred_a, pred_b = twin(batch_features)
        pred_hi = pred_a * assignment + pred_b * (1.0 - assignment)
        pred_ho = pred_a * (1.0 - assignment) + pred_b * assignment
        loss = _class_balanced_cross_entropy(pred_hi, batch_labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        last_loss = float(loss.detach().cpu())

        with torch.no_grad():
            confidence, prediction = pred_ho.softmax(dim=1).max(dim=1)
            flip_probability = (
                (confidence - 1.0 / num_classes) * num_classes / (num_classes - 1.0)
            ).clamp(0.0, 1.0)
            flip = torch.bernoulli(flip_probability).long().cpu()
            prediction = prediction.long().cpu()
            dynamic_labels[indices] = flip * prediction + (1 - flip) * dynamic_labels[indices]

    twin.eval()
    with torch.no_grad():
        pred_a, pred_b = twin(features.to(device))
        pred_a = pred_a.cpu()
        pred_b = pred_b.cpu()
        heldout_logits = pred_a * (1.0 - assignments) + pred_b * assignments
    cross_mistake = pred_a.argmax(1).ne(labels) | pred_b.argmax(1).ne(labels)
    return {
        "model": twin.state_dict(),
        "heldout_logits": heldout_logits,
        "assignments": assignments,
        "dynamic_labels": dynamic_labels,
        "cross_mistake": cross_mistake,
        "cross_mistake_rate": float(cross_mistake.float().mean()),
        "dynamic_label_flip_rate": float(dynamic_labels.ne(labels).float().mean()),
        "last_loss": last_loss,
    }


@torch.no_grad()
def validation_metrics(
    state_dict: dict,
    features: torch.Tensor,
    labels: torch.Tensor,
    styles: torch.Tensor,
    num_classes: int,
    device: str,
) -> dict:
    twin = TwinLinear(features.shape[1], num_classes).to(device)
    twin.load_state_dict(state_dict)
    twin.eval()
    pred_a, pred_b = twin(features.to(device))
    pred_a, pred_b = pred_a.cpu(), pred_b.cpu()
    cross_mistake = pred_a.argmax(1).ne(labels) | pred_b.argmax(1).ne(labels)
    result = {"cross_mistake_rate": float(cross_mistake.float().mean())}
    for name, logits in (("head_a", pred_a), ("head_b", pred_b)):
        worst, group_scores = group_accuracy(logits, labels, styles)
        result[name] = {
            "accuracy": float(logits.argmax(1).eq(labels).float().mean()),
            "worst_group_accuracy": float(worst),
            "group_accuracy": group_scores,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--lrs", type=float, nargs="+", required=True)
    parser.add_argument("--steps", type=int, default=5001)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--feature-batch-size", type=int, default=128)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--xrm-seed", type=int, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--expected-dataset",
        choices=("waterbirds", "celeba_wilds"),
        default="waterbirds",
        help=(
            "Fail closed unless the source config names this dataset.  The "
            "default preserves the frozen RecentBaselines/27 Waterbirds behavior; "
            "CelebABaselines explicitly opts into CelebA."
        ),
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_json_config(config_path)
    dataset_name = config.get("data", {}).get("name")
    if dataset_name != args.expected_dataset:
        raise ValueError(
            "XRM source-config dataset mismatch: "
            f"expected {args.expected_dataset!r}, got {dataset_name!r}"
        )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    device = args.device or resolve_device(config.get("device", "auto"))
    seed_everything(args.xrm_seed)

    # XRM feature extraction is deterministic and never constructs test.
    config["data"]["train_augment"] = False
    if dataset_name == "celeba_wilds":
        # XRM uses factual images, task labels, and split-local indices only.
        # Do not construct or read CelebA proxy-pair images.
        config["data"]["factual_only_splits"] = ["train", "val"]
    counterfactual_pair_constructed_or_loaded = dataset_name != "celeba_wilds"
    datasets = build_datasets(config, requested_splits=("train", "val"))
    started = time.perf_counter()
    train_features, train_labels, train_styles = extract_imagenet_resnet18_features(
        datasets["train"],
        device,
        args.feature_batch_size,
        int(config["data"].get("num_workers", 0)),
    )
    val_features, val_labels, val_styles = extract_imagenet_resnet18_features(
        datasets["val"],
        device,
        args.feature_batch_size,
        int(config["data"].get("num_workers", 0)),
    )
    feature_seconds = time.perf_counter() - started

    run_metadata = collect_run_metadata(ROOT)
    candidates = []
    for candidate_index, lr in enumerate(args.lrs):
        candidate_seed = args.xrm_seed + 1009 * candidate_index
        result = train_xrm_heads(
            train_features,
            train_labels,
            num_classes=int(config["data"]["num_classes"]),
            lr=lr,
            weight_decay=args.weight_decay,
            batch_size=args.batch_size,
            steps=args.steps,
            seed=candidate_seed,
            device=device,
        )
        val_metrics = validation_metrics(
            result["model"],
            val_features,
            val_labels,
            val_styles,
            int(config["data"]["num_classes"]),
            device,
        )
        artifact_path = out_dir / f"xrm_lr{lr:.0e}_seed{args.xrm_seed}.pt"
        artifact = {
            "artifact_type": "recent_baselines_xrm_train_heldout_logits_v1",
            "created_utc": utc_now_iso(),
            "split": "train",
            "loaded_splits": ["train", "val"],
            "test_accessed": False,
            "counterfactual_pair_used_by_xrm": False,
            "counterfactual_pair_constructed_or_loaded": (
                counterfactual_pair_constructed_or_loaded
            ),
            "heldout_logits": result["heldout_logits"],
            # XRM phase 2 treats the cross-mistake indicator as a binary
            # inferred attribute.  RecentBaselines used only heldout_logits for MAT;
            # the additive field below closes the separate XRM+GroupDRO arm
            # without changing or overwriting any RecentBaselines artifact.
            "train_inferred_styles": result["cross_mistake"].long(),
            "train_inferred_styles_sha256": tensor_sha256(result["cross_mistake"].long()),
            "inferred_style_semantics": ("logical_or(twin_head_a_error,twin_head_b_error)"),
            "assignments": result["assignments"],
            "train_labels": train_labels,
            "train_styles_used_for_training": False,
            "train_labels_sha256": tensor_sha256(train_labels),
            "train_features_sha256": tensor_sha256(train_features),
            "config_path": str(config_path),
            "config_sha256": sha256_file(config_path),
            "dataset_name": dataset_name,
            "feature_extractor": "torchvision_resnet18_IMAGENET1K_V1_penultimate_frozen",
            "xrm": {
                "equation_source": "facebookresearch/XRM@5e90815250aedea546b9e17ffd5d7e0a7c34c20f",
                "lr": lr,
                "weight_decay": args.weight_decay,
                "batch_size": args.batch_size,
                "steps": args.steps,
                "seed": candidate_seed,
                "class_balanced_loss": True,
                "cross_mistake_rate": result["cross_mistake_rate"],
                "dynamic_label_flip_rate": result["dynamic_label_flip_rate"],
                "last_loss": result["last_loss"],
                "validation": val_metrics,
            },
            "provenance": {
                "git_commit": run_metadata.get("git_commit"),
                "git_status": run_metadata.get("git_status"),
            },
        }
        torch.save(artifact, artifact_path)
        candidates.append(
            {
                "lr": lr,
                "artifact": str(artifact_path),
                "artifact_sha256": sha256_file(artifact_path),
                "cross_mistake_rate": result["cross_mistake_rate"],
                "dynamic_label_flip_rate": result["dynamic_label_flip_rate"],
                "validation": val_metrics,
            }
        )
        print(
            f"lr={lr:g} train_cross_mistake={result['cross_mistake_rate']:.4f} "
            f"val_cross_mistake={val_metrics['cross_mistake_rate']:.4f}",
            flush=True,
        )

    summary = {
        "artifact_type": "recent_baselines_xrm_candidate_summary_v1",
        "created_utc": utc_now_iso(),
        "status": "complete",
        "loaded_splits": ["train", "val"],
        "test_accessed": False,
        "counterfactual_pair_used_by_xrm": False,
        "counterfactual_pair_constructed_or_loaded": (counterfactual_pair_constructed_or_loaded),
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "dataset_name": dataset_name,
        "xrm_seed": args.xrm_seed,
        "feature_extraction_seconds": feature_seconds,
        "candidates": candidates,
        "provenance": run_metadata,
    }
    write_json(out_dir / "summary.json", to_jsonable(summary))
    print(f"wrote {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
