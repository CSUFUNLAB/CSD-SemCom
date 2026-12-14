"""Small, testable components for the RecentBaselines recent-method baselines.

The functions in this module contain only the equations needed by our
communication-system adaptations. They do not vendor author repositories.
"""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def mat_calibrated_log_shift(
    labels: torch.Tensor,
    heldout_logits: torch.Tensor,
    temperature: float,
    *,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Return the detached MAT calibrated logit shift for one minibatch.

    This follows ``MAT.get_shift`` in the authors' implementation: turn XRM
    held-out logits into ``p(y_ho|x)``, estimate ``p(y|y_ho)`` using labels in
    the current minibatch, then marginalize the held-out label. The authors'
    code concatenates ``labels.unique()`` and therefore shape-fails on a
    one-class minibatch. Our explicit class loop is identical when all classes
    occur and assigns zero joint mass to an absent class, keeping columns
    aligned for the rare one-class Waterbirds minibatch.
    """

    if labels.ndim != 1:
        raise ValueError("labels must be a one-dimensional tensor")
    if heldout_logits.ndim != 2 or heldout_logits.shape[0] != labels.shape[0]:
        raise ValueError("heldout_logits must have shape [len(labels), num_classes]")
    if heldout_logits.shape[1] < 2:
        raise ValueError("MAT requires at least two classes")
    if not math.isfinite(float(temperature)) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")

    num_classes = int(heldout_logits.shape[1])
    if labels.numel() == 0:
        raise ValueError("MAT cannot calibrate an empty minibatch")
    if int(labels.min()) < 0 or int(labels.max()) >= num_classes:
        raise ValueError("labels must lie in [0, num_classes)")
    p_yho_given_x = F.softmax(heldout_logits / float(temperature), dim=1)
    joint_columns = []
    for class_id in range(num_classes):
        mask = labels.eq(class_id)
        if mask.any():
            column = p_yho_given_x[mask].sum(dim=0) / float(labels.numel())
        else:
            column = torch.zeros(
                num_classes,
                dtype=p_yho_given_x.dtype,
                device=p_yho_given_x.device,
            )
        joint_columns.append(column)
    p_y_yho = torch.stack(joint_columns, dim=1)
    p_y_given_yho = p_y_yho / p_y_yho.sum(dim=1, keepdim=True).clamp_min(epsilon)
    calibrated = p_yho_given_x @ p_y_given_yho
    return torch.log(calibrated + epsilon).detach()


def neurontune_scores(
    features: torch.Tensor,
    labels: torch.Tensor,
    predictions: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    """Compute class-by-dimension NeuronTune biased-neuron scores.

    Score(k, d) is the median absolute activation on class-k mistakes minus
    the corresponding median on class-k correct predictions. Undefined cells
    (no correct or no mistaken example) are ``-inf`` and cannot be selected.
    """

    _validate_feature_labels(features, labels, num_classes)
    if predictions.shape != labels.shape:
        raise ValueError("predictions and labels must have identical shapes")
    scores = torch.full(
        (num_classes, features.shape[1]),
        -torch.inf,
        dtype=features.dtype,
        device=features.device,
    )
    magnitudes = features.abs()
    for class_id in range(num_classes):
        in_class = labels.eq(class_id)
        correct = in_class & predictions.eq(labels)
        mistaken = in_class & predictions.ne(labels)
        if correct.any() and mistaken.any():
            scores[class_id] = (
                magnitudes[mistaken].median(dim=0).values - magnitudes[correct].median(dim=0).values
            )
    return scores


def neurontune_biased_dimensions(
    scores: torch.Tensor,
    threshold: float = 0.0,
) -> torch.Tensor:
    """Return the sorted union of dimensions above the NeuronTune threshold."""

    if scores.ndim != 2:
        raise ValueError("scores must have shape [num_classes, feature_dim]")
    selected = torch.isfinite(scores) & scores.gt(float(threshold))
    return selected.any(dim=0).nonzero(as_tuple=False).flatten()


def eva_evidence_energy(
    features: torch.Tensor,
    labels: torch.Tensor,
    classifier_weight: torch.Tensor,
    classifier_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute EvA-E class-specific mean evidence energy.

    For class ``k`` and activation ``i`` the per-example energy is
    ``-softmax(logits)[k] * W[k, i] * activation[i]``. Entries for a class
    absent from ``labels`` are NaN so a caller cannot silently rank them.
    """

    num_classes, feature_dim = classifier_weight.shape
    _validate_feature_labels(features, labels, num_classes)
    if features.shape[1] != feature_dim:
        raise ValueError("classifier weight and feature dimensions differ")
    if classifier_bias is not None and classifier_bias.shape != (num_classes,):
        raise ValueError("classifier_bias must have shape [num_classes]")
    logits = F.linear(features, classifier_weight, classifier_bias)
    probabilities = F.softmax(logits, dim=1)
    energy = torch.full(
        (num_classes, feature_dim),
        torch.nan,
        dtype=features.dtype,
        device=features.device,
    )
    for class_id in range(num_classes):
        mask = labels.eq(class_id)
        if mask.any():
            sample_energy = (
                -probabilities[mask, class_id].unsqueeze(1)
                * classifier_weight[class_id].unsqueeze(0)
                * features[mask]
            )
            energy[class_id] = sample_energy.mean(dim=0)
    return energy


def eva_erasure_indices(
    evidence_energy: torch.Tensor,
    erase_fraction: float,
) -> list[torch.Tensor]:
    """Return class-specific low-energy dimensions erased by EvA-E."""

    if evidence_energy.ndim != 2:
        raise ValueError("evidence_energy must have shape [num_classes, feature_dim]")
    if not 0.0 <= float(erase_fraction) < 1.0:
        raise ValueError("erase_fraction must be in [0, 1)")
    feature_dim = int(evidence_energy.shape[1])
    erase_count = int(math.floor(float(erase_fraction) * feature_dim))
    indices = []
    for row in evidence_energy:
        if not torch.isfinite(row).all():
            raise ValueError("cannot rank a class with non-finite evidence energy")
        if erase_count == 0:
            indices.append(torch.empty(0, dtype=torch.long, device=row.device))
        else:
            indices.append(torch.argsort(row, stable=True)[:erase_count])
    return indices


def _validate_feature_labels(
    features: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
) -> None:
    if features.ndim != 2:
        raise ValueError("features must have shape [num_examples, feature_dim]")
    if labels.ndim != 1 or labels.shape[0] != features.shape[0]:
        raise ValueError("labels must have shape [num_examples]")
    if num_classes < 2:
        raise ValueError("num_classes must be at least two")
    if labels.numel() == 0:
        raise ValueError("features and labels cannot be empty")
    if int(labels.min()) < 0 or int(labels.max()) >= num_classes:
        raise ValueError("labels must lie in [0, num_classes)")
