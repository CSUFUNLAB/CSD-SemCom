import torch
from torch.nn import functional as F


def js_divergence_from_logits(
    logits_p: torch.Tensor,
    logits_q: torch.Tensor,
    *,
    reduction: str = "mean",
) -> torch.Tensor:
    """Jensen-Shannon divergence between categorical outputs."""
    log_p = F.log_softmax(logits_p, dim=-1)
    log_q = F.log_softmax(logits_q, dim=-1)
    p = log_p.exp()
    q = log_q.exp()
    m = 0.5 * (p + q).clamp_min(1e-8)
    log_m = m.log()
    kl_pm = (p * (log_p - log_m)).sum(dim=-1)
    kl_qm = (q * (log_q - log_m)).sum(dim=-1)
    per_sample = 0.5 * (kl_pm + kl_qm)
    if reduction == "none":
        return per_sample
    if reduction == "mean":
        return per_sample.mean()
    if reduction == "sum":
        return per_sample.sum()
    raise ValueError(f"Unknown reduction: {reduction!r}")


def effect_csd_loss(clean_logits: torch.Tensor, recv_logits: torch.Tensor) -> torch.Tensor:
    """Align receiver logits to a detached pre-channel reference."""
    return js_divergence_from_logits(clean_logits.detach(), recv_logits)


def counterfactual_csd_loss(
    logits_x: torch.Tensor,
    logits_x_cf: torch.Tensor,
    *,
    reduction: str = "mean",
) -> torch.Tensor:
    """Penalize disagreement between the two receiver predictions with gradients on both views."""
    return js_divergence_from_logits(logits_x, logits_x_cf, reduction=reduction)


def stop_gradient_kl_consistency_loss(
    logits_anchor: torch.Tensor,
    logits_counterfactual: torch.Tensor,
    *,
    curvature_scale: float = 0.25,
    reduction: str = "mean",
) -> torch.Tensor:
    """Ordinary teacher-student consistency with a detached original anchor.

    The default quarter scaling is fixed by the local quadratic expansion: near
    equal categorical distributions, one-sided KL has approximately four times
    the curvature of Jensen-Shannon divergence. It lets a shared outer weight
    represent a locally scale-matched comparison without test-set tuning.
    """
    if curvature_scale <= 0:
        raise ValueError("curvature_scale must be positive")
    target = F.softmax(logits_anchor.detach(), dim=-1)
    log_prediction = F.log_softmax(logits_counterfactual, dim=-1)
    per_sample = float(curvature_scale) * F.kl_div(
        log_prediction,
        target,
        reduction="none",
    ).sum(dim=-1)
    if reduction == "none":
        return per_sample
    if reduction == "mean":
        return per_sample.mean()
    if reduction == "sum":
        return per_sample.sum()
    raise ValueError(f"Unknown reduction: {reduction!r}")


def latent_counterfactual_csd_loss(
    z_hat_x: torch.Tensor,
    z_hat_x_cf: torch.Tensor,
    *,
    stop_gradient_anchor: bool = True,
) -> torch.Tensor:
    """Preserve the communicated semantic representation under a nuisance intervention.

    CF-task supervises only the final label. This loss separately tests whether
    the transmitted representation itself is invariant. Cosine distance avoids
    rewarding norm collapse; the ordinary task losses still enforce usefulness.
    """
    anchor = z_hat_x.detach() if stop_gradient_anchor else z_hat_x
    anchor = F.normalize(anchor, dim=-1)
    counterfactual = F.normalize(z_hat_x_cf, dim=-1)
    return (1.0 - (anchor * counterfactual).sum(dim=-1)).mean()
