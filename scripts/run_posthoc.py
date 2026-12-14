#!/usr/bin/env python
"""Leakage-safe EvA-E or NeuronTune adaptation for frozen Coupled Semantic Distortion systems."""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coupled_semantic_distortion.baselines.recent import (
    eva_evidence_energy,
    eva_erasure_indices,
    neurontune_biased_dimensions,
    neurontune_scores,
)
from coupled_semantic_distortion.channels.factory import build_channel
from coupled_semantic_distortion.data.factory import build_loaders
from coupled_semantic_distortion.losses.csd import counterfactual_csd_loss
from coupled_semantic_distortion.models.system import build_model
from coupled_semantic_distortion.utils.experiment import (
    append_jsonl,
    collect_run_metadata,
    sha256_file,
    to_jsonable,
    utc_now_iso,
    write_json,
)
from coupled_semantic_distortion.utils.metrics import group_accuracy
from coupled_semantic_distortion.utils.seed import resolve_device, seed_everything


@torch.no_grad()
def extract_hidden_features(
    model,
    channel,
    loader,
    device: str,
    draw_seeds: list[int],
    *,
    include_counterfactual: bool = True,
) -> dict[str, torch.Tensor]:
    """Cache factual/counterfactual receiver-head features over fixed draws."""

    model.eval()
    keys = ["features", "labels", "styles"]
    if include_counterfactual:
        keys.append("cf_features")
    result = {key: [] for key in keys}
    for draw_seed in draw_seeds:
        seed_everything(draw_seed)
        for batch in loader:
            factual = model(batch["x"].to(device), channel, sample=False)
            result["features"].append(
                model.task_head.hidden_features(factual["z_hat"]).detach().cpu()
            )
            if include_counterfactual:
                counterfactual = model(batch["x_cf"].to(device), channel, sample=False)
                result["cf_features"].append(
                    model.task_head.hidden_features(counterfactual["z_hat"]).detach().cpu()
                )
            result["labels"].append(batch["y"].detach().cpu())
            result["styles"].append(batch["style"].detach().cpu())
    return {key: torch.cat(values) for key, values in result.items()}


def class_balanced_sampler(labels: torch.Tensor, num_samples: int, seed: int):
    class_counts = torch.bincount(labels)
    if (class_counts == 0).any():
        raise ValueError("class-balanced refit requires every class")
    weights = class_counts.float().reciprocal()[labels]
    return WeightedRandomSampler(
        weights,
        num_samples=num_samples,
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )


def fit_constrained_linear_head(
    features: torch.Tensor,
    labels: torch.Tensor,
    initial_weight: torch.Tensor,
    initial_bias: torch.Tensor,
    *,
    feature_mask: torch.Tensor,
    weight_mask: torch.Tensor,
    epochs: int,
    batch_size: int,
    batches_per_epoch: int | None,
    lr: float,
    momentum: float,
    weight_decay: float,
    seed: int,
    device: str,
) -> tuple[dict[str, torch.Tensor], list[dict]]:
    """Refit only the final linear layer under global/class-specific masks."""

    if feature_mask.shape != (features.shape[1],):
        raise ValueError("feature_mask has the wrong dimension")
    if weight_mask.shape != initial_weight.shape:
        raise ValueError("weight_mask has the wrong dimension")
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    seed_everything(seed)
    head = nn.Linear(features.shape[1], initial_weight.shape[0]).to(device)
    with torch.no_grad():
        head.weight.copy_(initial_weight.to(device))
        head.bias.copy_(initial_bias.to(device))
        head.weight.mul_(weight_mask.to(device))
    optimizer = torch.optim.SGD(
        head.parameters(),
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
    )
    epoch_batches = (
        int(batches_per_epoch)
        if batches_per_epoch is not None
        else (len(labels) + batch_size - 1) // batch_size
    )
    sampler = class_balanced_sampler(
        labels,
        epoch_batches * batch_size * epochs,
        seed + 37,
    )
    loader = DataLoader(
        TensorDataset(features, labels),
        batch_size=batch_size,
        sampler=sampler,
    )
    iterator = iter(loader)
    feature_mask_device = feature_mask.to(device)
    weight_mask_device = weight_mask.to(device)
    history = []
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        total_correct = 0
        total = 0
        for _ in range(epoch_batches):
            batch_features, batch_labels = next(iterator)
            batch_features = batch_features.to(device) * feature_mask_device
            batch_labels = batch_labels.to(device)
            logits = head(batch_features)
            loss = F.cross_entropy(logits, batch_labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            head.weight.grad.mul_(weight_mask_device)
            optimizer.step()
            with torch.no_grad():
                head.weight.mul_(weight_mask_device)
            total_loss += float(loss.detach()) * len(batch_labels)
            total_correct += int(logits.argmax(1).eq(batch_labels).sum())
            total += len(batch_labels)
        history.append(
            {
                "epoch": epoch,
                "fit_loss": total_loss / max(1, total),
                "fit_accuracy": total_correct / max(1, total),
            }
        )
    return {
        "weight": head.weight.detach().cpu(),
        "bias": head.bias.detach().cpu(),
    }, history


@torch.no_grad()
def cached_validation_metrics(
    state: dict[str, torch.Tensor],
    cache: dict[str, torch.Tensor],
    *,
    feature_mask: torch.Tensor,
    weight_mask: torch.Tensor,
    cf_csd_weight: float = 0.1,
) -> dict:
    weight = state["weight"] * weight_mask
    logits = F.linear(cache["features"] * feature_mask, weight, state["bias"])
    labels = cache["labels"]
    accuracy = float(logits.argmax(1).eq(labels).float().mean())
    worst, group_scores = group_accuracy(logits, labels, cache["styles"])
    if cf_csd_weight != 0.0:
        if "cf_features" not in cache:
            raise ValueError("nonzero cf_csd_weight requires counterfactual features")
        cf_logits = F.linear(cache["cf_features"] * feature_mask, weight, state["bias"])
        cf_csd = float(counterfactual_csd_loss(logits, cf_logits))
    else:
        cf_csd = 0.0
    score = accuracy + 0.5 * float(worst) - cf_csd_weight * cf_csd
    return {
        "accuracy": accuracy,
        "worst_group_accuracy": float(worst),
        "group_accuracy": group_scores,
        "counterfactual_csd": cf_csd,
        "validation_score": score,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=["eva_e", "neurontune"])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--draw-seeds", type=int, nargs="+", default=list(range(42001, 42006)))
    parser.add_argument("--erase-ratios", type=float, nargs="+", default=None)
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--batches-per-epoch", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--posthoc-seed", type=int, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--factual-only-cache",
        action="store_true",
        help=(
            "Do not load or forward paired views.  CelebABaselines uses this for "
            "the no-pair EvA-E resource row."
        ),
    )
    parser.add_argument(
        "--selection-cf-csd-weight",
        type=float,
        default=0.1,
        help=(
            "Counterfactual-consistency term in post-hoc validation selection. "
            "Set to zero together with --factual-only-cache for no-pair methods."
        ),
    )
    args = parser.parse_args()
    if args.method == "eva_e" and args.batches_per_epoch is not None:
        raise ValueError("EvA-E uses one class-balanced resampled epoch per refit epoch")
    if args.method == "neurontune" and args.batches_per_epoch is None:
        args.batches_per_epoch = 200
    if not args.draw_seeds or len(set(args.draw_seeds)) != len(args.draw_seeds):
        raise ValueError("draw seeds must be a nonempty unique list")
    if args.selection_cf_csd_weight < 0:
        raise ValueError("selection CF-CSD weight must be non-negative")
    if args.factual_only_cache and args.selection_cf_csd_weight != 0.0:
        raise ValueError("--factual-only-cache requires --selection-cf-csd-weight 0")

    checkpoint_path = Path(args.checkpoint)
    checkpoint_sha256 = sha256_file(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = copy.deepcopy(checkpoint["config"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    device = args.device or resolve_device(config.get("device", "auto"))
    seed_everything(args.posthoc_seed)

    # Hard quarantine: this script constructs only train/validation datasets.
    # For factual-only CelebA caching, omitting the model forward is not enough:
    # the dataset must not construct or read proxy-pair images either.
    if args.factual_only_cache and config.get("data", {}).get("name") == "celeba_wilds":
        config["data"]["factual_only_splits"] = ["train", "val"]
    counterfactual_pair_constructed_or_loaded = not (
        args.factual_only_cache and config.get("data", {}).get("name") == "celeba_wilds"
    )
    loaders = build_loaders(config, requested_splits=("train", "val"))
    channel = build_channel(config).to(device)
    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    if not hasattr(model, "task_head"):
        raise TypeError("RecentBaselines post-hoc baselines require a single task head")

    started = time.perf_counter()
    train_cache = extract_hidden_features(
        model,
        channel,
        loaders["train"],
        device,
        args.draw_seeds,
        include_counterfactual=not args.factual_only_cache,
    )
    val_cache = extract_hidden_features(
        model,
        channel,
        loaders["val"],
        device,
        args.draw_seeds,
        include_counterfactual=not args.factual_only_cache,
    )
    cache_seconds = time.perf_counter() - started
    initial_weight = model.task_head.final_linear.weight.detach().cpu()
    initial_bias = model.task_head.final_linear.bias.detach().cpu()
    num_classes, feature_dim = initial_weight.shape
    candidates = []

    if args.method == "eva_e":
        erase_ratios = args.erase_ratios
        if erase_ratios is None:
            erase_ratios = [index / 100.0 for index in range(90)]
        if len(set(erase_ratios)) != len(erase_ratios):
            raise ValueError("erase ratios must be unique")
        evidence = eva_evidence_energy(
            train_cache["features"],
            train_cache["labels"],
            initial_weight,
            initial_bias,
        )
        method_evidence = {
            "evidence_energy": evidence,
            "erase_ratios": erase_ratios,
        }
        candidate_specs = []
        for ratio in erase_ratios:
            weight_mask = torch.ones_like(initial_weight)
            erased = eva_erasure_indices(evidence, ratio)
            for class_id, indices in enumerate(erased):
                weight_mask[class_id, indices] = 0.0
            candidate_specs.append(
                {
                    "candidate": {"erase_ratio": ratio},
                    "feature_mask": torch.ones(feature_dim),
                    "weight_mask": weight_mask,
                    "masked_dimensions": [row.tolist() for row in erased],
                }
            )
    else:
        with torch.no_grad():
            predictions = F.linear(val_cache["features"], initial_weight, initial_bias).argmax(1)
        scores = neurontune_scores(
            val_cache["features"],
            val_cache["labels"],
            predictions,
            num_classes,
        )
        biased_dimensions = neurontune_biased_dimensions(scores, args.threshold)
        feature_mask = torch.ones(feature_dim)
        feature_mask[biased_dimensions] = 0.0
        method_evidence = {
            "neuron_scores": scores,
            "threshold": args.threshold,
            "biased_dimensions": biased_dimensions,
        }
        candidate_specs = [
            {
                "candidate": {"threshold": args.threshold},
                "feature_mask": feature_mask,
                "weight_mask": torch.ones_like(initial_weight),
                "masked_dimensions": biased_dimensions.tolist(),
            }
        ]

    best_key = (-float("inf"), -float("inf"), -float("inf"))
    best = None
    for candidate_index, spec in enumerate(candidate_specs):
        state, history = fit_constrained_linear_head(
            train_cache["features"],
            train_cache["labels"],
            initial_weight,
            initial_bias,
            feature_mask=spec["feature_mask"],
            weight_mask=spec["weight_mask"],
            epochs=args.epochs,
            batch_size=args.batch_size,
            batches_per_epoch=args.batches_per_epoch,
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
            seed=args.posthoc_seed + 101 * candidate_index,
            device=device,
        )
        val_metrics = cached_validation_metrics(
            state,
            val_cache,
            feature_mask=spec["feature_mask"],
            weight_mask=spec["weight_mask"],
            cf_csd_weight=args.selection_cf_csd_weight,
        )
        record = {
            **spec["candidate"],
            "masked_dimensions": spec["masked_dimensions"],
            "history": history,
            "validation": val_metrics,
        }
        candidates.append(record)
        append_jsonl(out_dir / "candidates.jsonl", to_jsonable(record))
        key = (
            val_metrics["validation_score"],
            val_metrics["worst_group_accuracy"],
            val_metrics["accuracy"],
        )
        if key > best_key:
            best_key = key
            best = {"state": state, "spec": spec, "record": record}
        print(
            f"candidate={spec['candidate']} val_score={val_metrics['validation_score']:.6f} "
            f"val_wg={val_metrics['worst_group_accuracy']:.4f}",
            flush=True,
        )
    if best is None:
        raise RuntimeError("no post-hoc candidate completed")

    with torch.no_grad():
        model.task_head.final_linear.weight.copy_(best["state"]["weight"].to(device))
        model.task_head.final_linear.bias.copy_(best["state"]["bias"].to(device))
        model.task_head.final_linear.weight.mul_(best["spec"]["weight_mask"].to(device))
        model.task_head.feature_mask.copy_(best["spec"]["feature_mask"].to(device))
    masked_features = best["spec"]["feature_mask"].eq(0).nonzero(as_tuple=False).flatten().tolist()
    config["model"]["task_head_feature_mask"] = masked_features
    config["experiment_name"] = (
        f"{config.get('experiment_name', checkpoint_path.parent.name)}_{args.method}"
    )
    config["output_dir"] = str(out_dir)
    config["recent_baselines_posthoc"] = {
        "method": args.method,
        "base_checkpoint": str(checkpoint_path),
        "base_checkpoint_sha256": checkpoint_sha256,
        "loaded_splits": ["train", "val"],
        "test_accessed": False,
        "draw_seeds": args.draw_seeds,
        "posthoc_seed": args.posthoc_seed,
        "counterfactual_pair_accessed": not args.factual_only_cache,
        "counterfactual_pair_constructed_or_loaded": (counterfactual_pair_constructed_or_loaded),
        "selection_cf_csd_weight": args.selection_cf_csd_weight,
        "selection_metric": (
            "accuracy+0.5*worst_group_accuracy"
            if args.selection_cf_csd_weight == 0.0
            else (
                "accuracy+0.5*worst_group_accuracy-"
                f"{args.selection_cf_csd_weight:g}*counterfactual_csd"
            )
        ),
        "best_candidate": best["record"],
    }
    write_json(out_dir / "config.json", to_jsonable(config))
    run_metadata = collect_run_metadata(ROOT)
    checkpoint_payload = {
        "epoch": args.epochs,
        "config": config,
        "model": model.state_dict(),
        "summary": None,
        "recent_baselines_posthoc": config["recent_baselines_posthoc"],
        "provenance": {
            "git_commit": run_metadata.get("git_commit"),
            "git_status": run_metadata.get("git_status"),
            "base_checkpoint_sha256": checkpoint_sha256,
        },
    }
    torch.save(checkpoint_payload, out_dir / "best.pt")
    torch.save(method_evidence, out_dir / "method_evidence.pt")
    summary = {
        "artifact_type": "recent_baselines_posthoc_selection_v1",
        "created_utc": utc_now_iso(),
        "status": "complete",
        "method": args.method,
        "loaded_splits": ["train", "val"],
        "test_accessed": False,
        "counterfactual_pair_accessed": not args.factual_only_cache,
        "counterfactual_pair_constructed_or_loaded": (counterfactual_pair_constructed_or_loaded),
        "selection_cf_csd_weight": args.selection_cf_csd_weight,
        "base_checkpoint": str(checkpoint_path),
        "base_checkpoint_sha256": checkpoint_sha256,
        "best_checkpoint": str(out_dir / "best.pt"),
        "best_checkpoint_sha256": sha256_file(out_dir / "best.pt"),
        "best_candidate": best["record"],
        "num_candidates": len(candidates),
        "cache_seconds": cache_seconds,
        "train_cache_size": len(train_cache["labels"]),
        "val_cache_size": len(val_cache["labels"]),
        "provenance": run_metadata,
    }
    write_json(out_dir / "summary.json", to_jsonable(summary))
    write_json(out_dir / "metadata.json", to_jsonable(run_metadata))
    print(f"wrote {out_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
