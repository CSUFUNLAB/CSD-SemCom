"""Fixed low-label follow-up; hidden labels are absent from training manifests."""

import time
import torch
from torch.nn import functional as F
from coupled_semantic_distortion.engine.trainer import Trainer
from coupled_semantic_distortion.engine.bn_policy import edited_batchnorm_statistics
from coupled_semantic_distortion.losses.csd import (
    counterfactual_csd_loss,
    effect_csd_loss,
    stop_gradient_kl_consistency_loss,
)


def lowlabel_terms(out, edited, y, labeled, pseudo_threshold=0.95):
    """Never index a supervised loss with an unobserved target; retain zero gradients."""
    assert labeled.dtype == torch.bool and y.ndim == labeled.ndim == 1
    assert torch.all(y[~labeled] == -100), "Unlabeled targets must be physically redacted"
    zero = (out["recv_logits"].sum() + edited["recv_logits"].sum()) * 0.0
    if labeled.any():
        task_per_sample = F.cross_entropy(out["recv_logits"][labeled], y[labeled], reduction="none")
        task = task_per_sample.mean()
        clean = F.cross_entropy(out["clean_logits"][labeled], y[labeled])
        edited_ce = F.cross_entropy(edited["recv_logits"][labeled], y[labeled])
        labeled_correct = (out["recv_logits"][labeled].argmax(-1) == y[labeled]).sum().item()
    else:
        task_per_sample = out["recv_logits"].new_empty(0)
        task = clean = edited_ce = zero
        labeled_correct = 0
    unlabelled = ~labeled
    if unlabelled.any():
        factual_logits = out["recv_logits"][unlabelled]
        edited_logits = edited["recv_logits"][unlabelled]
        js = counterfactual_csd_loss(factual_logits, edited_logits)
        kl = stop_gradient_kl_consistency_loss(factual_logits, edited_logits, curvature_scale=0.25)
        # Use the cleaner, factual prediction as the pseudo-label teacher.
        confidence, pseudo = out["clean_logits"][unlabelled].detach().softmax(-1).max(-1)
        accepted = confidence >= pseudo_threshold
        # Normalize by all unlabeled examples, including those below threshold.
        pseudo_ce = (F.cross_entropy(edited_logits, pseudo, reduction="none") * accepted).mean()
        accepted_count = int(accepted.sum().item())
    else:
        js = kl = pseudo_ce = zero
        accepted_count = 0
    return dict(
        task=task,
        task_per_sample=task_per_sample,
        clean=clean,
        edited_ce=edited_ce,
        js=js,
        kl=kl,
        pseudo_ce=pseudo_ce,
        labeled_correct=labeled_correct,
        labeled_count=int(labeled.sum().item()),
        unlabeled_count=int(unlabelled.sum().item()),
        accepted_count=accepted_count,
    )


class LowLabelTrainer(Trainer):
    def __init__(self, config):
        super().__init__(config)
        assert set(self.loaders) == {"train", "val"}
        records = self.loaders["train"].dataset.records
        assert sum(bool(r["label_available"]) for r in records) == config["study"]["labeled_count"]
        allowed = {
            "source_id",
            "pet_image",
            "trimap",
            "background",
            "background_cf",
            "y",
            "style",
            "style_cf",
            "label_available",
        }
        for r in records:
            assert set(r) == allowed
            if not r["label_available"]:
                assert r["y"] == r["style"] == r["style_cf"] == -100

    def _train_one_epoch(self, epoch):
        started = time.monotonic()
        self.model.train()
        cfg = self.config
        loss_cfg = cfg["loss"]
        arm = cfg["study"]["arm"]
        pair_weight = self._scheduled_value("counterfactual_csd_weight", epoch)
        effect_weight = self._scheduled_value("effect_csd_weight", epoch)
        pseudo_weight = self._scheduled_value("pseudo_ce_weight", epoch)
        totals = {
            k: 0.0
            for k in [
                "loss",
                "task",
                "clean_task",
                "cf_task",
                "effect_csd",
                "pair_js",
                "soft_kl",
                "pseudo_ce",
                "group_dro",
            ]
        }
        counts = dict(examples=0, labeled=0, unlabeled=0, pseudo_accepted=0, labeled_correct=0)
        for step, batch in enumerate(self.loaders["train"], 1):
            x = batch["x"].to(self.device)
            edited_x = batch["x_cf"].to(self.device)
            y = batch["y"].to(self.device)
            labeled = batch["label_available"].to(self.device)
            styles = batch["style"].to(self.device)
            assert torch.all(styles[~labeled] == -100)
            latent_noise = torch.randn(
                x.shape[0], cfg["model"]["semantic_dim"], device=self.device, dtype=x.dtype
            )
            noise = torch.randn(
                x.shape[0], cfg["model"]["channel_dim"], device=self.device, dtype=x.dtype
            )
            out = self.model(
                x,
                self.channel,
                sample=False,
                latent_standard_noise=latent_noise,
                channel_standard_noise=noise,
            )
            with edited_batchnorm_statistics(self.model, cfg["train"]["edited_bn_policy"]):
                edited = self.model(
                    edited_x,
                    self.channel,
                    sample=False,
                    latent_standard_noise=latent_noise,
                    channel_standard_noise=noise,
                )
            terms = lowlabel_terms(out, edited, y, labeled, cfg["study"]["pseudo_threshold"])
            group = (
                self._group_dro_loss(terms["task_per_sample"], y[labeled], styles[labeled])
                if labeled.any()
                else terms["task"] * 0.0
            )
            effect = effect_csd_loss(out["clean_logits"], out["recv_logits"])
            loss = (
                terms["task"]
                + 0.2 * terms["clean"]
                + 0.5 * terms["edited_ce"]
                + group
                + effect_weight * effect
            )
            if arm in {"csd", "hybrid"}:
                loss = loss + pair_weight * terms["js"]
            if arm == "soft_kl":
                loss = loss + pair_weight * terms["kl"]
            if arm in {"pseudo_ce", "hybrid"}:
                loss = loss + pseudo_weight * terms["pseudo_ce"]
            assert torch.isfinite(loss), "Non-finite loss is an engineering failure"
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            assert torch.stack(
                [
                    torch.isfinite(p.grad).all()
                    for p in self.model.parameters()
                    if p.grad is not None
                ]
            ).all()
            self.optimizer.step()
            n = len(y)
            values = dict(
                loss=loss,
                task=terms["task"],
                clean_task=terms["clean"],
                cf_task=terms["edited_ce"],
                effect_csd=effect,
                pair_js=terms["js"],
                soft_kl=terms["kl"],
                pseudo_ce=terms["pseudo_ce"],
                group_dro=group,
            )
            for key, value in values.items():
                totals[key] += float(value.detach()) * n
            counts["examples"] += n
            counts["labeled"] += terms["labeled_count"]
            counts["unlabeled"] += terms["unlabeled_count"]
            counts["pseudo_accepted"] += terms["accepted_count"]
            counts["labeled_correct"] += terms["labeled_correct"]
        metrics = {k: v / counts["examples"] for k, v in totals.items()}
        metrics.update(
            acc=counts["labeled_correct"] / max(1, counts["labeled"]),
            pseudo_acceptance=counts["pseudo_accepted"] / max(1, counts["unlabeled"]),
            labeled_examples=counts["labeled"],
            unlabeled_examples=counts["unlabeled"],
            epoch_seconds=time.monotonic() - started,
            effect_csd_weight=effect_weight,
            pair_weight=pair_weight,
            pseudo_weight=pseudo_weight,
        )
        return metrics
