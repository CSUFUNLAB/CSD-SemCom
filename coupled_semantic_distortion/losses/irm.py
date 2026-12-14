"""Invariant-risk penalties used by the RobustnessExtensions direct-prior baselines.

The two penalties are intentionally separate:

* ``irmv1_scale_penalty`` is the usual IRMv1 dummy-classifier-scale penalty.
* ``receiver_classifier_gradient_penalty`` implements the classifier-parameter
  gradient norm appearing in Eq. (18) of VIFE.  It is an equation-faithful
  adaptation rather than an official-code reproduction (the authors' public
  repository did not contain executable source as of 2026-07-19).
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch.nn import functional as F


def _validate_inputs(
    logits: torch.Tensor,
    targets: torch.Tensor,
    environments: torch.Tensor,
) -> None:
    if logits.ndim != 2:
        raise ValueError(f"logits must be [batch, classes], got {tuple(logits.shape)}")
    if targets.ndim != 1 or environments.ndim != 1:
        raise ValueError("targets and environments must be one-dimensional")
    if logits.shape[0] != targets.shape[0] or targets.shape[0] != environments.shape[0]:
        raise ValueError("logits, targets and environments must have the same batch size")
    if logits.shape[0] == 0:
        raise ValueError("IRM penalties require a non-empty batch")


def _environment_masks(environments: torch.Tensor) -> list[torch.Tensor]:
    return [environments == env_id for env_id in torch.unique(environments.detach())]


def irmv1_scale_penalty(
    logits: torch.Tensor,
    targets: torch.Tensor,
    environments: torch.Tensor,
) -> torch.Tensor:
    """Mean per-environment IRMv1 dummy-scale gradient penalty.

    Each environment risk is differentiated with respect to a scalar multiplier
    fixed at one.  ``create_graph=True`` is required so that the subsequent
    training backward pass updates the representation and classifier.
    """

    _validate_inputs(logits, targets, environments)
    scale = torch.ones((), device=logits.device, dtype=logits.dtype, requires_grad=True)
    penalties = []
    for mask in _environment_masks(environments):
        risk = F.cross_entropy(logits[mask] * scale, targets[mask])
        gradient = torch.autograd.grad(risk, scale, create_graph=True)[0]
        penalties.append(gradient.square())
    return torch.stack(penalties).mean()


def receiver_classifier_gradient_penalty(
    logits: torch.Tensor,
    targets: torch.Tensor,
    environments: torch.Tensor,
    classifier_parameters: Iterable[torch.nn.Parameter],
) -> torch.Tensor:
    """Mean squared receiver-classifier gradient norm across environments.

    This corresponds to ``E_d ||grad_phi R_d||_2^2`` in VIFE Eq. (18).  The
    norm is deliberately *not* divided by parameter count; normalizing it would
    change the published objective and silently alter the meaning of lambda.
    """

    _validate_inputs(logits, targets, environments)
    parameters = tuple(parameter for parameter in classifier_parameters if parameter.requires_grad)
    if not parameters:
        raise ValueError("receiver classifier has no trainable parameters")

    penalties = []
    for mask in _environment_masks(environments):
        risk = F.cross_entropy(logits[mask], targets[mask])
        gradients = torch.autograd.grad(
            risk,
            parameters,
            create_graph=True,
            retain_graph=True,
            allow_unused=False,
        )
        penalties.append(sum(gradient.square().sum() for gradient in gradients))
    return torch.stack(penalties).mean()


def resolve_environment_ids(
    *,
    mode: str,
    y: torch.Tensor,
    style: torch.Tensor,
    batch_environment: torch.Tensor | None,
    num_styles: int,
) -> torch.Tensor:
    """Resolve the explicitly configured environment resource for IRM/VIFE."""

    if mode == "batch_env":
        if batch_environment is None:
            raise KeyError("irm_environment='batch_env' requires batch['env']")
        return batch_environment
    if mode == "style":
        return style
    if mode == "group":
        if num_styles <= 0:
            raise ValueError("num_styles must be positive for group environments")
        return y * int(num_styles) + style
    raise ValueError(f"Unknown loss.irm_environment={mode!r}; expected batch_env, style, or group")
