from collections import defaultdict
from typing import Any, Dict

import torch
from torch.nn import functional as F

from coupled_semantic_distortion.channels.awgn import AWGNChannel
from coupled_semantic_distortion.channels.fading import RayleighFadingChannel
from coupled_semantic_distortion.losses.csd import counterfactual_csd_loss, effect_csd_loss
from coupled_semantic_distortion.utils.metrics import (
    AverageMeter,
    accuracy_from_logits,
    group_accuracy,
    prediction_summary,
)


def _comparison_metrics(
    original_logits: torch.Tensor,
    cf_logits: torch.Tensor,
    targets: torch.Tensor,
    cf_styles: torch.Tensor,
    prefix: str,
) -> Dict[str, Any]:
    original_pred = original_logits.argmax(dim=-1)
    cf_pred = cf_logits.argmax(dim=-1)
    correct = original_pred == targets
    cf_correct = cf_pred == targets
    cf_worst, cf_group_scores = group_accuracy(cf_logits, targets, cf_styles)
    return {
        f"{prefix}original_acc": float(correct.float().mean().item()),
        f"{prefix}acc": float(cf_correct.float().mean().item()),
        f"{prefix}task_loss": float(F.cross_entropy(cf_logits, targets).item()),
        f"{prefix}csd": float(counterfactual_csd_loss(original_logits, cf_logits).item()),
        f"{prefix}worst_group_acc": cf_worst,
        f"{prefix}group_acc": cf_group_scores,
        f"{prefix}group_count": group_count(targets, cf_styles),
        f"{prefix}flip_rate": float((original_pred != cf_pred).float().mean().item()),
        f"{prefix}both_correct": float((correct & cf_correct).float().mean().item()),
        f"{prefix}original_only_correct": float((correct & ~cf_correct).float().mean().item()),
        f"{prefix}only_correct": float((~correct & cf_correct).float().mean().item()),
        f"{prefix}neither_correct": float((~correct & ~cf_correct).float().mean().item()),
        f"{prefix}acc_drop": float(
            correct.float().mean().item() - cf_correct.float().mean().item()
        ),
    }


@torch.no_grad()
def evaluate(model, channel, loader, device: str, min_group_count: int = 20) -> Dict[str, Any]:
    """Evaluate task performance and versioned counterfactual semantics.

    Legacy ``cf_*`` received fields retain their original meaning: x and x_cf
    are transmitted with independent channel randomness. New fields explicitly
    distinguish clean/pre-channel, paired-AWGN, and independent-channel CF
    comparisons.
    """

    model.eval()
    meters = {
        "loss": AverageMeter(),
        "acc": AverageMeter(),
        "recv_acc": AverageMeter(),
        "clean_acc": AverageMeter(),
        "effect_csd": AverageMeter(),
        "symbol_power": AverageMeter(),
        "received_power": AverageMeter(),
        "z_norm": AverageMeter(),
        "z_hat_norm": AverageMeter(),
    }
    independent_logits = []
    independent_cf_logits = []
    clean_logits = []
    clean_cf_logits = []
    independent_z = []
    independent_cf_z = []
    independent_z_hat = []
    independent_cf_z_hat = []
    paired_logits = []
    paired_cf_logits = []
    paired_z_hat = []
    paired_cf_z_hat = []
    all_targets = []
    all_styles = []
    all_cf_styles = []
    paired_awgn_available = isinstance(channel, AWGNChannel)
    paired_rayleigh_available = isinstance(channel, RayleighFadingChannel)
    paired_available = paired_awgn_available or paired_rayleigh_available
    paired_prefix = "cf_paired_rayleigh_" if paired_rayleigh_available else "cf_paired_awgn_"
    independent_prefix = (
        "cf_independent_rayleigh_" if paired_rayleigh_available else "cf_independent_awgn_"
    )

    for batch in loader:
        x = batch["x"].to(device)
        x_cf = batch["x_cf"].to(device)
        y = batch["y"].to(device)
        style = batch["style"].to(device)
        style_cf = batch.get("style_cf", batch["style"]).to(device)

        out = model(x, channel, sample=False)
        out_cf = model(x_cf, channel, sample=False)
        task_loss = F.cross_entropy(out["recv_logits"], y)
        e_csd = effect_csd_loss(out["clean_logits"], out["recv_logits"])
        recv_acc = accuracy_from_logits(out["recv_logits"], y)
        clean_acc = accuracy_from_logits(out["clean_logits"], y)
        n = x.size(0)
        meters["loss"].update(task_loss.item(), n)
        meters["acc"].update(recv_acc, n)
        meters["recv_acc"].update(recv_acc, n)
        meters["clean_acc"].update(clean_acc, n)
        meters["effect_csd"].update(e_csd.item(), n)
        meters["symbol_power"].update(out["symbols"].pow(2).mean().item(), n)
        meters["received_power"].update(out["received"].pow(2).mean().item(), n)
        meters["z_norm"].update(out["z"].norm(dim=1).mean().item(), n)
        meters["z_hat_norm"].update(out["z_hat"].norm(dim=1).mean().item(), n)

        independent_logits.append(out["recv_logits"].detach().cpu())
        independent_cf_logits.append(out_cf["recv_logits"].detach().cpu())
        clean_logits.append(out["clean_logits"].detach().cpu())
        clean_cf_logits.append(out_cf["clean_logits"].detach().cpu())
        independent_z.append(out["z"].detach().cpu())
        independent_cf_z.append(out_cf["z"].detach().cpu())
        independent_z_hat.append(out["z_hat"].detach().cpu())
        independent_cf_z_hat.append(out_cf["z_hat"].detach().cpu())

        if paired_available:
            standard_noise = torch.randn_like(out["symbols"])
            standard_fading = (
                torch.randn(x.shape[0], 2, device=out["symbols"].device, dtype=out["symbols"].dtype)
                if paired_rayleigh_available
                else None
            )
            paired_out = model(
                x,
                channel,
                sample=False,
                channel_standard_noise=standard_noise,
                channel_standard_fading=standard_fading,
            )
            paired_out_cf = model(
                x_cf,
                channel,
                sample=False,
                channel_standard_noise=standard_noise,
                channel_standard_fading=standard_fading,
            )
            paired_logits.append(paired_out["recv_logits"].detach().cpu())
            paired_cf_logits.append(paired_out_cf["recv_logits"].detach().cpu())
            paired_z_hat.append(paired_out["z_hat"].detach().cpu())
            paired_cf_z_hat.append(paired_out_cf["z_hat"].detach().cpu())

        all_targets.append(y.detach().cpu())
        all_styles.append(style.detach().cpu())
        all_cf_styles.append(style_cf.detach().cpu())

    logits = torch.cat(independent_logits, dim=0)
    cf_logits = torch.cat(independent_cf_logits, dim=0)
    pre_logits = torch.cat(clean_logits, dim=0)
    pre_cf_logits = torch.cat(clean_cf_logits, dim=0)
    z = torch.cat(independent_z, dim=0)
    z_cf = torch.cat(independent_cf_z, dim=0)
    z_hat = torch.cat(independent_z_hat, dim=0)
    z_hat_cf = torch.cat(independent_cf_z_hat, dim=0)
    targets = torch.cat(all_targets, dim=0)
    styles = torch.cat(all_styles, dim=0)
    cf_styles = torch.cat(all_cf_styles, dim=0)

    worst, group_scores = group_accuracy(logits, targets, styles)
    counts = group_count(targets, styles)
    group_values = list(group_scores.values())
    eligible_group_values = [
        score
        for group, score in group_scores.items()
        if counts.get(group, 0) >= int(min_group_count)
    ]
    result: Dict[str, Any] = {k: v.avg for k, v in meters.items()}
    result["worst_group_acc"] = worst
    result["macro_group_acc"] = sum(group_values) / max(1, len(group_values))
    result["worst_group_acc_min_count"] = (
        min(eligible_group_values) if eligible_group_values else worst
    )
    result["num_groups"] = len(group_scores)
    result["num_groups_min_count"] = len(eligible_group_values)
    result["group_acc"] = group_scores
    result["group_count"] = counts
    result.update(prediction_summary(logits, targets, num_classes=logits.shape[-1]))

    clean_comparison = _comparison_metrics(
        pre_logits,
        pre_cf_logits,
        targets,
        cf_styles,
        "cf_clean_prechannel_",
    )
    independent_comparison = _comparison_metrics(
        logits,
        cf_logits,
        targets,
        cf_styles,
        "cf_independent_channel_",
    )
    result.update(clean_comparison)
    result.update(independent_comparison)
    clean_z_distance = 1.0 - F.cosine_similarity(z, z_cf, dim=-1)
    independent_z_hat_distance = 1.0 - F.cosine_similarity(z_hat, z_hat_cf, dim=-1)
    result["cf_clean_prechannel_z_cosine_distance"] = float(clean_z_distance.mean().item())
    result["cf_independent_channel_z_hat_cosine_distance"] = float(
        independent_z_hat_distance.mean().item()
    )

    if paired_available:
        paired = torch.cat(paired_logits, dim=0)
        paired_cf = torch.cat(paired_cf_logits, dim=0)
        paired_comparison = _comparison_metrics(
            paired,
            paired_cf,
            targets,
            cf_styles,
            paired_prefix,
        )
        result.update(paired_comparison)
        paired_zhat = torch.cat(paired_z_hat, dim=0)
        paired_zhat_cf = torch.cat(paired_cf_z_hat, dim=0)
        paired_distance = 1.0 - F.cosine_similarity(paired_zhat, paired_zhat_cf, dim=-1)
        result[paired_prefix + "z_hat_cosine_distance"] = float(paired_distance.mean().item())
        for key, value in independent_comparison.items():
            result[key.replace("cf_independent_channel_", independent_prefix)] = value
        result[independent_prefix + "z_hat_cosine_distance"] = result[
            "cf_independent_channel_z_hat_cosine_distance"
        ]

    # Backward-compatible fields: received CF remains independent-channel.
    result["cf_task_loss"] = result["cf_independent_channel_task_loss"]
    result["cf_acc"] = result["cf_independent_channel_acc"]
    result["cf_csd"] = result["cf_independent_channel_csd"]
    result["cf_worst_group_acc"] = result["cf_independent_channel_worst_group_acc"]
    result["cf_group_acc"] = result["cf_independent_channel_group_acc"]
    result["cf_group_count"] = result["cf_independent_channel_group_count"]
    result["cf_flip_rate"] = result["cf_independent_channel_flip_rate"]
    result["cf_both_correct"] = result["cf_independent_channel_both_correct"]
    result["cf_original_only_correct"] = result["cf_independent_channel_original_only_correct"]
    result["cf_only_correct"] = result["cf_independent_channel_only_correct"]
    result["cf_neither_correct"] = result["cf_independent_channel_neither_correct"]
    result["cf_acc_drop"] = result["cf_independent_channel_acc_drop"]
    result["cf_z_cosine_distance"] = result["cf_clean_prechannel_z_cosine_distance"]
    result["cf_z_hat_cosine_distance"] = result["cf_independent_channel_z_hat_cosine_distance"]
    result["cf_metric_semantics_version"] = "v2_clean_paired_independent"
    result["legacy_cf_received_semantics"] = "independent_channel_noise_v1"
    result["cf_paired_awgn_available"] = paired_awgn_available
    result["cf_paired_rayleigh_available"] = paired_rayleigh_available
    result["channel_model_version"] = getattr(channel, "model_version", type(channel).__name__)
    return result


def group_count(targets: torch.Tensor, styles: torch.Tensor) -> Dict[str, int]:
    buckets: defaultdict[str, int] = defaultdict(int)
    for y, s in zip(targets.cpu().tolist(), styles.cpu().tolist()):
        buckets[f"y={y},style={s}"] += 1
    return dict(sorted(buckets.items()))
