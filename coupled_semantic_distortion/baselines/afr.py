"""Auditable utilities for the AFR communication adaptation.

The weighting equations follow the public implementation of Automatic Feature
Reweighting (Qiu et al., ICML 2023).  Dataset splitting is deliberately kept
separate from the weights so tests can verify that no group annotation enters
either operation.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import torch


AFR_SPLIT_ARTIFACT_TYPE = "standalone_baselines_afr_train_split_v1"


def make_train_split(
    total_examples: int,
    seed: int,
    erm_fraction: float = 0.8,
) -> dict[str, Any]:
    """Create a deterministic random 80/20 split without labels or groups."""

    if total_examples < 2:
        raise ValueError("AFR needs at least two training examples")
    if not 0.0 < erm_fraction < 1.0:
        raise ValueError("erm_fraction must lie strictly between zero and one")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    permutation = torch.randperm(total_examples, generator=generator).tolist()
    erm_count = int(erm_fraction * total_examples)
    if erm_count <= 0 or erm_count >= total_examples:
        raise ValueError("AFR split would leave an empty stage")
    erm_indices = [int(index) for index in permutation[:erm_count]]
    reweight_indices = [int(index) for index in permutation[erm_count:]]
    assignment_sha256 = hashlib.sha256(
        json.dumps(
            {
                "erm_indices": erm_indices,
                "reweight_indices": reweight_indices,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return {
        "artifact_type": AFR_SPLIT_ARTIFACT_TYPE,
        "split": "train",
        "seed": int(seed),
        "erm_fraction": float(erm_fraction),
        "total_examples": int(total_examples),
        "erm_count": len(erm_indices),
        "reweight_count": len(reweight_indices),
        "erm_indices": erm_indices,
        "reweight_indices": reweight_indices,
        "assignment_sha256": assignment_sha256,
        "selection_inputs": ["seed", "total_examples", "erm_fraction"],
        "train_task_labels_used": False,
        "train_group_labels_used": False,
        "test_accessed": False,
    }


def validate_train_split(
    manifest: dict[str, Any],
    total_examples: int,
) -> tuple[list[int], list[int]]:
    """Validate and return the disjoint exhaustive AFR train partitions."""

    if manifest.get("artifact_type") != AFR_SPLIT_ARTIFACT_TYPE:
        raise ValueError("unexpected AFR split artifact type")
    if (
        manifest.get("split") != "train"
        or manifest.get("test_accessed") is not False
        or manifest.get("train_group_labels_used") is not False
    ):
        raise ValueError("AFR split provenance gate failed")
    if int(manifest.get("total_examples", -1)) != int(total_examples):
        raise ValueError("AFR split total_examples mismatch")
    erm = [int(index) for index in manifest.get("erm_indices", [])]
    reweight = [int(index) for index in manifest.get("reweight_indices", [])]
    if not erm or not reweight:
        raise ValueError("AFR split must contain two non-empty partitions")
    if len(erm) != len(set(erm)) or len(reweight) != len(set(reweight)):
        raise ValueError("AFR split contains duplicate indices")
    if set(erm) & set(reweight):
        raise ValueError("AFR train partitions overlap")
    if set(erm) | set(reweight) != set(range(total_examples)):
        raise ValueError("AFR train partitions are not exhaustive")
    expected_sha256 = hashlib.sha256(
        json.dumps(
            {"erm_indices": erm, "reweight_indices": reweight},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if manifest.get("assignment_sha256") != expected_sha256:
        raise ValueError("AFR split assignment hash mismatch")
    return erm, reweight


def automatic_feature_reweighting(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float,
    rebalance_classes: bool = True,
) -> torch.Tensor:
    """Return normalized AFR weights from the frozen parent predictions.

    This matches the public code:
    ``w_i = exp(-gamma * softmax(logits_i)[y_i])``; when requested, each
    class is multiplied by ``N / N_y`` before the weights are normalized.
    """

    if logits.ndim != 2:
        raise ValueError("AFR logits must be rank two")
    if targets.ndim != 1 or logits.shape[0] != targets.shape[0]:
        raise ValueError("AFR targets must align with logits")
    if logits.shape[0] == 0:
        raise ValueError("AFR cannot weight an empty dataset")
    if not torch.isfinite(logits).all():
        raise ValueError("AFR logits contain non-finite values")
    if gamma < 0:
        raise ValueError("AFR gamma must be non-negative")
    targets = targets.to(dtype=torch.long, device=logits.device)
    if int(targets.min().item()) < 0 or int(targets.max().item()) >= logits.shape[1]:
        raise ValueError("AFR target lies outside the classifier output range")
    probabilities = logits.softmax(dim=-1)
    true_probability = probabilities.gather(1, targets[:, None]).squeeze(1)
    weights = torch.exp(-float(gamma) * true_probability)
    if rebalance_classes:
        total = targets.numel()
        for class_id in torch.unique(targets):
            class_mask = targets == class_id
            class_count = int(class_mask.sum().item())
            weights[class_mask] *= float(total) / float(class_count)
    normalizer = weights.sum()
    if not torch.isfinite(normalizer) or normalizer <= 0:
        raise ValueError("AFR weights have an invalid normalizer")
    return (weights / normalizer).detach()
