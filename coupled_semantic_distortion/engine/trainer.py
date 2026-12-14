import time
import math
from numbers import Number
from pathlib import Path
from typing import Any, Dict

import torch
from torch.nn import functional as F

from coupled_semantic_distortion.baselines.recent import mat_calibrated_log_shift
from coupled_semantic_distortion.channels.factory import build_channel
from coupled_semantic_distortion.data.factory import build_loaders
from coupled_semantic_distortion.engine.checkpoint_selection import (
    LEXICOGRAPHIC_SELECTION_ID,
    is_lexicographic_better,
    lexicographic_metadata,
)
from coupled_semantic_distortion.engine.evaluator import evaluate
from coupled_semantic_distortion.engine.bn_policy import edited_batchnorm_statistics
from coupled_semantic_distortion.losses.csd import (
    counterfactual_csd_loss,
    effect_csd_loss,
    latent_counterfactual_csd_loss,
    stop_gradient_kl_consistency_loss,
)
from coupled_semantic_distortion.losses.ib import gaussian_kl_to_standard_normal
from coupled_semantic_distortion.losses.irm import (
    irmv1_scale_penalty,
    receiver_classifier_gradient_penalty,
    resolve_environment_ids,
)
from coupled_semantic_distortion.models.system import build_model
from coupled_semantic_distortion.utils.config import save_json_config
from coupled_semantic_distortion.utils.experiment import (
    append_jsonl,
    collect_run_metadata,
    finalize_run_metadata,
    sha256_file,
    to_jsonable,
    write_json,
    write_json_artifact,
)
from coupled_semantic_distortion.utils.metrics import AverageMeter, accuracy_from_logits
from coupled_semantic_distortion.utils.seed import resolve_device, seed_everything


PAIR_CSD_LOGIT_KEYS = {
    "receiver_task": "recv_logits",
    "prechannel_task": "clean_logits",
}


def resolve_pair_csd_logits(
    output: Dict[str, torch.Tensor],
    counterfactual_output: Dict[str, torch.Tensor],
    location: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select same-scale task logits for the frozen ConsistencyLocation location ablation."""
    try:
        key = PAIR_CSD_LOGIT_KEYS[location]
    except KeyError as exc:
        raise ValueError(
            "Unknown loss.counterfactual_csd_location: "
            f"{location!r}; expected one of {sorted(PAIR_CSD_LOGIT_KEYS)}"
        ) from exc
    return output[key], counterfactual_output[key]


class Trainer:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        selection_metric = config.get("train", {}).get("save_best_metric")
        if not isinstance(selection_metric, str) or not selection_metric:
            raise ValueError("train.save_best_metric must be a non-empty explicit field.")
        if not selection_metric.startswith("val_"):
            raise ValueError("train.save_best_metric must name a validation metric (val_*).")
        self.checkpoint_selection = str(
            config.get("train", {}).get("checkpoint_selection", "validation_only")
        )
        if self.checkpoint_selection not in {"validation_only", LEXICOGRAPHIC_SELECTION_ID}:
            raise ValueError(f"Unknown checkpoint_selection: {self.checkpoint_selection!r}")
        self.started_monotonic = time.perf_counter()
        seed_everything(int(config.get("seed", 0)))
        self.device = resolve_device(config.get("device", "auto"))
        self.output_dir = Path(config.get("output_dir", "runs/default"))
        if self.output_dir.exists() and any(self.output_dir.iterdir()):
            raise FileExistsError(
                f"Refusing to overwrite nonempty run directory: {self.output_dir}"
            )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.output_dir / "config.json"
        self.metadata_path = self.output_dir / "metadata.json"
        save_json_config(config, str(self.config_path))
        self.run_metadata = collect_run_metadata(Path.cwd())
        write_json(self.metadata_path, self.run_metadata)
        self.final_test_after_freeze = bool(
            config.get("train", {}).get("final_test_after_freeze", True)
        )
        requested_splits = (
            ("train", "val", "test") if self.final_test_after_freeze else ("train", "val")
        )
        self.loaders = build_loaders(config, requested_splits=requested_splits)
        self.channel = build_channel(config).to(self.device)
        self.model = build_model(config).to(self.device)
        model_cfg = config.get("model", {})
        self.latent_sampling_config_explicit = "sample_latent_train" in model_cfg
        self.sample_latent_train = bool(
            model_cfg.get(
                "sample_latent_train",
                model_cfg.get("use_variational_encoder", True),
            )
        )
        if not self.latent_sampling_config_explicit:
            print(
                "warning: legacy config has no model.sample_latent_train; "
                f"using backward-compatible value {self.sample_latent_train}",
                flush=True,
            )
        optim_cfg = config.get("optim", {})
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(optim_cfg.get("lr", 1e-3)),
            weight_decay=float(optim_cfg.get("weight_decay", 1e-5)),
        )
        self.scheduler = self._build_scheduler(optim_cfg)
        self.best_metric = -1e9
        self.best_epoch = 0
        self.best_summary: Dict[str, Any] = {}
        self.last_summary: Dict[str, Any] = {}
        self.best_final_summary: Dict[str, Any] = {}
        self.last_final_summary: Dict[str, Any] = {}
        self.final_evaluations: Dict[str, Any] = {}
        self.group_dro_q: torch.Tensor | None = None
        self.mixup_alpha = float(config.get("loss", {}).get("mixup_alpha", 0.0))
        if self.mixup_alpha < 0:
            raise ValueError("loss.mixup_alpha must be non-negative")
        self.mat_temperature = float(config.get("loss", {}).get("mat_temperature", 0.0))
        self.mat_heldout_logits: torch.Tensor | None = None
        self.mat_artifact_sha256: str | None = None
        self.group_style_labels: torch.Tensor | None = None
        self.group_style_artifact_sha256: str | None = None
        mat_path = config.get("loss", {}).get("mat_heldout_logits_path")
        if mat_path is not None:
            self._load_mat_artifact(Path(mat_path))
        elif self.mat_temperature != 0.0:
            raise ValueError("loss.mat_temperature requires loss.mat_heldout_logits_path")
        if self.mat_heldout_logits is not None and self.mixup_alpha != 0.0:
            raise ValueError("Mixup and MAT are separate RecentBaselines baseline arms")
        group_style_path = config.get("loss", {}).get("group_style_artifact_path")
        if group_style_path is not None:
            self._load_group_style_artifact(Path(group_style_path))
        if self.group_style_labels is not None:
            if float(config.get("loss", {}).get("group_dro_weight", 0.0)) == 0.0:
                raise ValueError("loss.group_style_artifact_path requires nonzero group_dro_weight")
            if self.mixup_alpha != 0.0 or self.mat_heldout_logits is not None:
                raise ValueError("XRM-inferred GroupDRO, Mixup, and MAT are separate baseline arms")

    def train(self) -> None:
        status = "failed"
        epochs = int(self.config.get("train", {}).get("epochs", 20))
        eval_every = max(1, int(self.config.get("train", {}).get("eval_every", 1)))
        try:
            for epoch in range(1, epochs + 1):
                train_metrics = self._train_one_epoch(epoch)
                do_eval = (epoch % eval_every == 0) or epoch == epochs
                if not do_eval:
                    summary = {
                        "epoch": epoch,
                        **{f"train_{k}": v for k, v in train_metrics.items()},
                    }
                    self.last_summary = summary
                    print(self._format_summary(summary), flush=True)
                    append_jsonl(self.output_dir / "metrics.jsonl", to_jsonable(summary))
                    self._save_last(epoch, summary)
                    self._write_summary(epoch)
                    if self.scheduler is not None:
                        self.scheduler.step()
                    continue

                # Checkpoint selection is validation-only. Test is evaluated
                # after best.pt and last.pt have been frozen.
                val_metrics = self._evaluate_loader(self.loaders["val"])
                val_score = self._validation_score(val_metrics)
                summary = {
                    "epoch": epoch,
                    "val_score": val_score,
                    **{f"train_{k}": v for k, v in train_metrics.items()},
                    **{f"val_{k}": v for k, v in val_metrics.items()},
                }
                summary.update(self._selection_metadata(summary))
                metric_value = self._selection_metric(summary)
                self.last_summary = summary
                print(self._format_summary(summary), flush=True)
                append_jsonl(self.output_dir / "metrics.jsonl", to_jsonable(summary))
                self._save_last(epoch, summary)
                if self._is_better_checkpoint(summary, metric_value):
                    self.best_metric = metric_value
                    self.best_epoch = epoch
                    self.best_summary = summary
                    self._save_checkpoint("best.pt", epoch, summary)
                self._write_summary(epoch)
                if self.scheduler is not None:
                    self.scheduler.step()

            if self.final_test_after_freeze:
                self._run_final_test_evaluations(epochs)
            else:
                self._write_summary(epochs)
            status = "complete"
        finally:
            artifact_paths = [
                self.config_path,
                self.output_dir / "metrics.jsonl",
                self.output_dir / "summary.json",
                self.output_dir / "best.pt",
                self.output_dir / "last.pt",
                self.output_dir / "final_eval_best.json",
                self.output_dir / "final_eval_best.json.sha256.json",
                self.output_dir / "final_eval_last.json",
                self.output_dir / "final_eval_last.json.sha256.json",
            ]
            finalize_run_metadata(
                self.metadata_path,
                self.started_monotonic,
                artifact_paths,
                status=status,
            )

    def _train_one_epoch(self, epoch: int) -> Dict[str, Any]:
        epoch_start_monotonic = time.perf_counter()
        self.model.train()
        base_meter_names = [
            "loss",
            "acc",
            "clean_acc",
            "task",
            "clean_task",
            "effect_csd",
            "ib",
            "group_dro",
            "rex",
            "irm",
        ]
        loss_cfg = self.config.get("loss", {})
        log_every = int(self.config.get("train", {}).get("log_every", 50))
        effect_weight = self._scheduled_value("effect_csd_weight", epoch)
        cf_csd_weight = self._scheduled_value("counterfactual_csd_weight", epoch)
        latent_cf_csd_weight = self._scheduled_value("latent_cf_csd_weight", epoch)
        ib_weight = self._scheduled_value("ib_beta", epoch)
        irm_weight = self._irm_weight(epoch)
        irm_mode = str(loss_cfg.get("irm_mode", "irmv1_scale"))
        if irm_mode not in {"irmv1_scale", "receiver_classifier_gradient"}:
            raise ValueError(f"Unknown loss.irm_mode: {irm_mode!r}")
        irm_environment = str(loss_cfg.get("irm_environment", "batch_env"))
        rex_environment = str(loss_cfg.get("rex_environment", "group"))
        cf_task_weight = float(loss_cfg.get("cf_task_weight", 0.0))
        cf_csd_kind = str(loss_cfg.get("counterfactual_csd_kind", "js_symmetric"))
        if cf_csd_kind not in {"js_symmetric", "stopgrad_kl_quarter"}:
            raise ValueError(f"Unknown loss.counterfactual_csd_kind: {cf_csd_kind!r}")
        cf_csd_location = str(loss_cfg.get("counterfactual_csd_location", "receiver_task"))
        if cf_csd_location not in PAIR_CSD_LOGIT_KEYS:
            raise ValueError(
                "Unknown loss.counterfactual_csd_location: "
                f"{cf_csd_location!r}; expected one of {sorted(PAIR_CSD_LOGIT_KEYS)}"
            )
        # The matched arm still runs the edited view during warmup and when its
        # loss weight is zero. Skipping it would change BN updates and RNG use.
        always_cf_forward = bool(self.config.get("train", {}).get("always_cf_forward", False))
        edited_bn_policy = str(self.config.get("train", {}).get("edited_bn_policy", "shared"))
        if edited_bn_policy not in {"shared", "factual_only"}:
            raise ValueError(f"Unknown edited_bn_policy: {edited_bn_policy!r}")
        match_paired_rng_without_cf = bool(
            self.config.get("train", {}).get("match_paired_rng_without_cf", False)
        )
        need_cf_forward = (
            always_cf_forward
            or cf_task_weight != 0.0
            or cf_csd_weight != 0.0
            or latent_cf_csd_weight != 0.0
        )
        if self.mixup_alpha != 0.0 and (
            need_cf_forward
            or float(loss_cfg.get("group_dro_weight", 0.0)) != 0.0
            or float(loss_cfg.get("rex_weight", 0.0)) != 0.0
            or irm_weight != 0.0
        ):
            raise ValueError(
                "RecentBaselines Mixup is a task-only sanity baseline and cannot be combined "
                "with paired, group, REx, or IRM objectives"
            )
        paired_cf_noise = bool(self.config.get("train", {}).get("paired_cf_noise", False))
        meter_names = list(base_meter_names)
        if self.mixup_alpha != 0.0:
            meter_names.append("mixup_lambda")
        if self.mat_heldout_logits is not None:
            meter_names.append("mat_shift_abs_mean")
        if need_cf_forward:
            meter_names.extend(
                [
                    "cf_acc",
                    "cf_task",
                    "cf_csd",
                    "latent_cf_csd",
                    "pair_weight",
                    "pair_valid_fraction",
                ]
            )
        meters = {name: AverageMeter() for name in meter_names}
        cf_forward_batches = 0

        benchmark_cfg = self.config.get("benchmark", {})
        benchmark_requested = bool(benchmark_cfg.get("enabled", False))
        benchmark_epoch = int(benchmark_cfg.get("epoch", 1))
        if benchmark_requested and benchmark_epoch < 1:
            raise ValueError("benchmark epoch must be >= 1")
        benchmark_enabled = benchmark_requested and epoch == benchmark_epoch
        benchmark_warmup_steps = int(benchmark_cfg.get("warmup_steps", 50))
        benchmark_measure_steps = int(benchmark_cfg.get("measure_steps", 500))
        if benchmark_enabled and (benchmark_warmup_steps < 0 or benchmark_measure_steps <= 0):
            raise ValueError("benchmark warmup_steps must be >= 0 and measure_steps must be > 0")

        if benchmark_enabled:
            total_benchmark_steps = benchmark_warmup_steps + benchmark_measure_steps

            def benchmark_batches():
                iterator = iter(self.loaders["train"])
                for benchmark_step in range(1, total_benchmark_steps + 1):
                    try:
                        benchmark_batch = next(iterator)
                    except StopIteration:
                        iterator = iter(self.loaders["train"])
                        benchmark_batch = next(iterator)
                    yield benchmark_step, benchmark_batch

            batch_stream = benchmark_batches()
        else:
            batch_stream = enumerate(self.loaders["train"], start=1)

        benchmark_start_unix = None
        benchmark_end_unix = None
        benchmark_start_monotonic = None
        benchmark_elapsed = None
        benchmark_examples = 0
        benchmark_peak_allocated = None
        benchmark_peak_reserved = None
        cuda_benchmark = benchmark_enabled and torch.device(self.device).type == "cuda"

        for step, batch in batch_stream:
            if benchmark_enabled and step == benchmark_warmup_steps + 1:
                if cuda_benchmark:
                    torch.cuda.synchronize(self.device)
                    torch.cuda.reset_peak_memory_stats(self.device)
                benchmark_start_unix = time.time()
                benchmark_start_monotonic = time.perf_counter()
            x = batch["x"].to(self.device)
            y = batch["y"].to(self.device)
            style = batch["style"].to(self.device)
            group_dro_style = style
            if self.group_style_labels is not None:
                sample_index = batch.get("sample_index")
                if sample_index is None:
                    raise KeyError(
                        "inferred-group GroupDRO requires a stable sample_index "
                        "from the training dataset"
                    )
                group_dro_style = self.group_style_labels.index_select(
                    0, sample_index.to(dtype=torch.long, device="cpu")
                ).to(self.device)
            mixup_permutation = None
            mixup_lambda = None
            if self.mixup_alpha != 0.0:
                mixup_permutation = torch.randperm(x.shape[0], device=self.device)
                mixup_lambda = float(
                    torch.distributions.Beta(self.mixup_alpha, self.mixup_alpha).sample()
                )
                x = mixup_lambda * x + (1.0 - mixup_lambda) * x[mixup_permutation]
            batch_environment = batch.get("env")
            if batch_environment is not None:
                batch_environment = batch_environment.to(self.device)
            latent_noise = None
            channel_noise = None
            channel_fading = None
            # Draw once per minibatch and pass the same noise to both paths.
            # The deterministic ResNet uses the channel draw only.
            if paired_cf_noise and (need_cf_forward or match_paired_rng_without_cf):
                latent_noise = torch.randn(
                    x.shape[0],
                    int(self.config["model"]["semantic_dim"]),
                    device=self.device,
                    dtype=x.dtype,
                )
                channel_noise = torch.randn(
                    x.shape[0],
                    int(self.config["model"]["channel_dim"]),
                    device=self.device,
                    dtype=x.dtype,
                )
                if getattr(self.channel, "supports_explicit_fading", False):
                    channel_fading = torch.randn(
                        x.shape[0],
                        2,
                        device=self.device,
                        dtype=x.dtype,
                    )
            out = self.model(
                x,
                self.channel,
                sample=self.sample_latent_train,
                latent_standard_noise=latent_noise,
                channel_standard_noise=channel_noise,
                channel_standard_fading=channel_fading,
            )

            out_cf = None
            cf_task = None
            cf_csd = None
            latent_cf_csd = None
            if need_cf_forward:
                x_cf = batch["x_cf"].to(self.device)
                pair_weights = batch.get("pair_weight")
                if pair_weights is None:
                    pair_weights = torch.ones(x.shape[0], device=self.device, dtype=x.dtype)
                else:
                    pair_weights = pair_weights.to(self.device, dtype=x.dtype).reshape(-1)
                pair_valid = batch.get("cf_pair_valid")
                if pair_valid is None:
                    pair_valid = torch.ones(x.shape[0], device=self.device, dtype=torch.bool)
                else:
                    pair_valid = pair_valid.to(self.device, dtype=torch.bool).reshape(-1)
                with edited_batchnorm_statistics(self.model, edited_bn_policy):
                    out_cf = self.model(
                        x_cf,
                        self.channel,
                        sample=self.sample_latent_train,
                        latent_standard_noise=latent_noise,
                        channel_standard_noise=channel_noise,
                        channel_standard_fading=channel_fading,
                    )
                cf_task = F.cross_entropy(out_cf["recv_logits"], y)
                pair_logits, pair_logits_cf = resolve_pair_csd_logits(
                    out,
                    out_cf,
                    cf_csd_location,
                )
                if cf_csd_kind == "js_symmetric":
                    cf_csd_per_sample = counterfactual_csd_loss(
                        pair_logits,
                        pair_logits_cf,
                        reduction="none",
                    )
                else:
                    cf_csd_per_sample = stop_gradient_kl_consistency_loss(
                        pair_logits,
                        pair_logits_cf,
                        reduction="none",
                    )
                if bool(loss_cfg.get("use_pair_weights", False)):
                    denominator = pair_weights.sum().clamp_min(torch.finfo(x.dtype).eps)
                    cf_csd = (cf_csd_per_sample * pair_weights).sum() / denominator
                else:
                    cf_csd = cf_csd_per_sample.mean()
                latent_cf_csd = latent_counterfactual_csd_loss(
                    out["z_hat"],
                    out_cf["z_hat"],
                    stop_gradient_anchor=bool(loss_cfg.get("latent_cf_csd_stop_gradient", True)),
                )
                cf_forward_batches += 1

            mat_shift = None
            if self.mat_heldout_logits is not None:
                sample_index = batch.get("sample_index")
                if sample_index is None:
                    raise KeyError("MAT requires a stable sample_index from the training dataset")
                heldout_logits = self.mat_heldout_logits.index_select(
                    0, sample_index.to(dtype=torch.long, device="cpu")
                ).to(self.device)
                mat_shift = mat_calibrated_log_shift(
                    y,
                    heldout_logits,
                    self.mat_temperature,
                )
                task_logits = out["recv_logits"] + mat_shift
            else:
                task_logits = out["recv_logits"]
            if mixup_permutation is not None and mixup_lambda is not None:
                per_sample_task = self._mixup_cross_entropy(
                    task_logits,
                    y,
                    mixup_permutation,
                    mixup_lambda,
                )
                per_sample_clean_task = self._mixup_cross_entropy(
                    out["clean_logits"],
                    y,
                    mixup_permutation,
                    mixup_lambda,
                )
                clean_task = per_sample_clean_task.mean()
            else:
                per_sample_task = F.cross_entropy(task_logits, y, reduction="none")
                clean_task = F.cross_entropy(out["clean_logits"], y)
            task = per_sample_task.mean()
            e_csd = effect_csd_loss(out["clean_logits"], out["recv_logits"])
            ib = gaussian_kl_to_standard_normal(out["mu"], out["logvar"])
            group_dro = self._group_dro_loss(per_sample_task, y, group_dro_style)
            rex_weight = float(loss_cfg.get("rex_weight", 0.0))
            if rex_weight != 0.0:
                rex_environment_ids = resolve_environment_ids(
                    mode=rex_environment,
                    y=y,
                    style=style,
                    batch_environment=batch_environment,
                    num_styles=int(self.config.get("data", {}).get("num_styles", 2)),
                )
                rex = self._environment_risk_variance(per_sample_task, rex_environment_ids)
            else:
                rex = torch.zeros((), device=self.device)
            if irm_weight != 0.0:
                environment_ids = resolve_environment_ids(
                    mode=irm_environment,
                    y=y,
                    style=style,
                    batch_environment=batch_environment,
                    num_styles=int(self.config.get("data", {}).get("num_styles", 2)),
                )
                if irm_mode == "irmv1_scale":
                    irm = irmv1_scale_penalty(out["recv_logits"], y, environment_ids)
                else:
                    if not hasattr(self.model, "task_head"):
                        raise TypeError(
                            "receiver_classifier_gradient IRM currently requires a single task_head"
                        )
                    irm = receiver_classifier_gradient_penalty(
                        out["recv_logits"],
                        y,
                        environment_ids,
                        self.model.task_head.parameters(),
                    )
            else:
                irm = torch.zeros((), device=self.device)

            loss = (
                float(loss_cfg.get("task_weight", 1.0)) * task
                + float(loss_cfg.get("clean_task_weight", 0.2)) * clean_task
                + effect_weight * e_csd
                + ib_weight * ib
                + float(loss_cfg.get("group_dro_weight", 0.0)) * group_dro
                + rex_weight * rex
                + irm_weight * irm
            )
            if (
                out_cf is not None
                and cf_task is not None
                and cf_csd is not None
                and latent_cf_csd is not None
            ):
                loss = (
                    loss
                    + cf_task_weight * cf_task
                    + cf_csd_weight * cf_csd
                    + latent_cf_csd_weight * latent_cf_csd
                )

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()

            if benchmark_enabled and step > benchmark_warmup_steps:
                benchmark_examples += int(x.size(0))
            if benchmark_enabled and step == total_benchmark_steps:
                if cuda_benchmark:
                    torch.cuda.synchronize(self.device)
                benchmark_end_unix = time.time()
                benchmark_elapsed = time.perf_counter() - float(benchmark_start_monotonic)
                if cuda_benchmark:
                    benchmark_peak_allocated = int(torch.cuda.max_memory_allocated(self.device))
                    benchmark_peak_reserved = int(torch.cuda.max_memory_reserved(self.device))

            n = x.size(0)
            meters["loss"].update(loss.item(), n)
            meters["acc"].update(accuracy_from_logits(out["recv_logits"], y), n)
            meters["clean_acc"].update(accuracy_from_logits(out["clean_logits"], y), n)
            meters["task"].update(task.item(), n)
            meters["clean_task"].update(clean_task.item(), n)
            meters["effect_csd"].update(e_csd.item(), n)
            meters["ib"].update(ib.item(), n)
            meters["group_dro"].update(group_dro.item(), n)
            meters["rex"].update(rex.item(), n)
            meters["irm"].update(irm.item(), n)
            if mixup_lambda is not None:
                meters["mixup_lambda"].update(mixup_lambda, n)
            if mat_shift is not None:
                meters["mat_shift_abs_mean"].update(mat_shift.abs().mean().item(), n)
            if out_cf is not None and cf_task is not None and cf_csd is not None:
                meters["cf_acc"].update(accuracy_from_logits(out_cf["recv_logits"], y), n)
                meters["cf_task"].update(cf_task.item(), n)
                meters["cf_csd"].update(cf_csd.item(), n)
                meters["latent_cf_csd"].update(latent_cf_csd.item(), n)
                meters["pair_weight"].update(pair_weights.mean().item(), n)
                meters["pair_valid_fraction"].update(pair_valid.float().mean().item(), n)
            if step % log_every == 0:
                cf_text = (
                    f" cf_csd={meters['cf_csd'].avg:.4f}" if "cf_csd" in meters else " cf_csd=n/a"
                )
                print(
                    f"epoch={epoch} step={step} "
                    f"loss={meters['loss'].avg:.4f} acc={meters['acc'].avg:.4f} "
                    f"effect_csd={meters['effect_csd'].avg:.4f}{cf_text}",
                    flush=True,
                )

        if torch.device(self.device).type == "cuda":
            torch.cuda.synchronize(self.device)
        full_epoch_elapsed = time.perf_counter() - epoch_start_monotonic
        metrics: Dict[str, Any] = {k: v.avg for k, v in meters.items()}
        metrics["full_epoch_wall_seconds"] = full_epoch_elapsed
        metrics["full_epoch_examples_per_second"] = meters["task"].count / full_epoch_elapsed
        metrics["effect_csd_weight"] = effect_weight
        metrics["cf_csd_weight"] = cf_csd_weight
        metrics["latent_cf_csd_weight"] = latent_cf_csd_weight
        metrics["cf_task_weight"] = cf_task_weight
        metrics["cf_csd_kind"] = cf_csd_kind
        metrics["ib_beta"] = ib_weight
        metrics["irm_weight"] = irm_weight
        metrics["irm_mode"] = irm_mode
        metrics["irm_environment"] = irm_environment
        metrics["rex_environment"] = rex_environment
        metrics["lr"] = self.optimizer.param_groups[0]["lr"]
        metrics["cf_forward_executed"] = need_cf_forward
        metrics["cf_forward_batches"] = cf_forward_batches
        metrics["always_cf_forward"] = always_cf_forward
        metrics["sample_latent_train"] = self.sample_latent_train
        metrics["latent_sampling_config_explicit"] = self.latent_sampling_config_explicit
        metrics["paired_cf_noise"] = paired_cf_noise
        metrics["use_pair_weights"] = bool(loss_cfg.get("use_pair_weights", False))
        metrics["mixup_alpha"] = self.mixup_alpha
        metrics["mat_temperature"] = self.mat_temperature
        metrics["mat_artifact_sha256"] = self.mat_artifact_sha256
        metrics["group_style_artifact_sha256"] = self.group_style_artifact_sha256
        metrics["group_style_source"] = (
            "artifact" if self.group_style_labels is not None else "dataset"
        )
        if benchmark_enabled:
            if benchmark_elapsed is None or benchmark_elapsed <= 0:
                raise RuntimeError("benchmark timing window did not complete")
            metrics.update(
                {
                    "benchmark_enabled": True,
                    "benchmark_epoch": benchmark_epoch,
                    "benchmark_warmup_steps": benchmark_warmup_steps,
                    "benchmark_measure_steps": benchmark_measure_steps,
                    "benchmark_measurement_start_unix": benchmark_start_unix,
                    "benchmark_measurement_end_unix": benchmark_end_unix,
                    "benchmark_elapsed_seconds": benchmark_elapsed,
                    "benchmark_examples": benchmark_examples,
                    "benchmark_seconds_per_step": benchmark_elapsed
                    / float(benchmark_measure_steps),
                    "benchmark_examples_per_second": benchmark_examples / benchmark_elapsed,
                    "benchmark_forward_images_per_second": benchmark_examples
                    * (2 if need_cf_forward else 1)
                    / benchmark_elapsed,
                    "benchmark_peak_memory_allocated_bytes": benchmark_peak_allocated,
                    "benchmark_peak_memory_reserved_bytes": benchmark_peak_reserved,
                    "benchmark_full_epoch_wall_seconds": full_epoch_elapsed,
                }
            )
        return metrics

    @staticmethod
    def _mixup_cross_entropy(
        logits: torch.Tensor,
        labels: torch.Tensor,
        permutation: torch.Tensor,
        interpolation: float,
    ) -> torch.Tensor:
        if not 0.0 <= interpolation <= 1.0:
            raise ValueError("Mixup interpolation must lie in [0, 1]")
        first = F.cross_entropy(logits, labels, reduction="none")
        second = F.cross_entropy(logits, labels[permutation], reduction="none")
        return interpolation * first + (1.0 - interpolation) * second

    def _load_mat_artifact(self, path: Path) -> None:
        if self.mat_temperature <= 0:
            raise ValueError("loss.mat_temperature must be positive when MAT is enabled")
        if not path.is_file():
            raise FileNotFoundError(f"MAT held-out-logit artifact not found: {path}")
        try:
            artifact = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            artifact = torch.load(path, map_location="cpu")
        if not isinstance(artifact, dict):
            raise TypeError("MAT artifact must be a dictionary")
        if artifact.get("artifact_type") != "recent_baselines_xrm_train_heldout_logits_v1":
            raise ValueError("unrecognized MAT artifact_type")
        if artifact.get("split") != "train" or artifact.get("test_accessed") is not False:
            raise ValueError("MAT artifact must be explicitly train-only and test-quarantined")
        artifact_dataset = artifact.get("dataset_name")
        config_dataset = getattr(self, "config", {}).get("data", {}).get("name")
        if artifact_dataset is not None and artifact_dataset != config_dataset:
            raise ValueError(
                "MAT artifact dataset mismatch: "
                f"artifact={artifact_dataset!r}, config={config_dataset!r}"
            )
        heldout_logits = artifact.get("heldout_logits")
        if not isinstance(heldout_logits, torch.Tensor) or heldout_logits.ndim != 2:
            raise ValueError("MAT artifact heldout_logits must be a rank-two tensor")
        expected_examples = len(self.loaders["train"].dataset)
        expected_classes = int(self.config["data"]["num_classes"])
        if tuple(heldout_logits.shape) != (expected_examples, expected_classes):
            raise ValueError(
                "MAT heldout-logit shape mismatch: "
                f"expected {(expected_examples, expected_classes)}, "
                f"got {tuple(heldout_logits.shape)}"
            )
        if not torch.isfinite(heldout_logits).all():
            raise ValueError("MAT heldout logits contain non-finite values")
        self.mat_heldout_logits = heldout_logits.detach().to(dtype=torch.float32)
        self.mat_artifact_sha256 = sha256_file(path)

    def _load_group_style_artifact(self, path: Path) -> None:
        """Load split-local XRM cross-mistakes for GroupDRO training only."""

        if not path.is_file():
            raise FileNotFoundError(f"inferred-group artifact not found: {path}")
        try:
            artifact = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            artifact = torch.load(path, map_location="cpu")
        if not isinstance(artifact, dict):
            raise TypeError("inferred-group artifact must be a dictionary")
        if artifact.get("artifact_type") != "recent_baselines_xrm_train_heldout_logits_v1":
            raise ValueError("unrecognized inferred-group artifact_type")
        if artifact.get("split") != "train" or artifact.get("test_accessed") is not False:
            raise ValueError("inferred-group artifact must be train-only and test-quarantined")
        if artifact.get("train_styles_used_for_training") is not False:
            raise ValueError("XRM artifact must attest that true train styles were not used")
        artifact_dataset = artifact.get("dataset_name")
        config_dataset = getattr(self, "config", {}).get("data", {}).get("name")
        if artifact_dataset is not None and artifact_dataset != config_dataset:
            raise ValueError(
                "inferred-group artifact dataset mismatch: "
                f"artifact={artifact_dataset!r}, config={config_dataset!r}"
            )
        styles = artifact.get("train_inferred_styles")
        if not isinstance(styles, torch.Tensor) or styles.ndim != 1:
            raise ValueError("inferred-group artifact train_inferred_styles must be rank one")
        expected_examples = len(self.loaders["train"].dataset)
        if tuple(styles.shape) != (expected_examples,):
            raise ValueError(
                "inferred-group shape mismatch: "
                f"expected {(expected_examples,)}, got {tuple(styles.shape)}"
            )
        if styles.dtype == torch.bool:
            styles = styles.long()
        elif styles.dtype not in {
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        }:
            raise ValueError("inferred group labels must have integer dtype")
        styles = styles.to(dtype=torch.long)
        unique = torch.unique(styles)
        if not torch.all((unique == 0) | (unique == 1)):
            raise ValueError("XRM inferred group labels must be binary")
        if unique.numel() != 2:
            raise ValueError("degenerate XRM inferred group labels contain only one value")
        self.group_style_labels = styles.detach()
        self.group_style_artifact_sha256 = sha256_file(path)

    def _build_scheduler(self, optim_cfg: Dict[str, Any]):
        name = str(optim_cfg.get("scheduler", "none")).lower()
        if name in {"", "none", "null"}:
            return None
        epochs = int(self.config.get("train", {}).get("epochs", 20))
        if name == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=max(1, epochs),
                eta_min=float(optim_cfg.get("min_lr", 1e-5)),
            )
        if name == "step":
            return torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=max(1, int(optim_cfg.get("step_size", max(1, epochs // 3)))),
                gamma=float(optim_cfg.get("gamma", 0.5)),
            )
        raise ValueError(f"Unknown optimizer scheduler: {name}")

    @staticmethod
    def _group_losses(
        per_sample_loss: torch.Tensor,
        y: torch.Tensor,
        style: torch.Tensor,
    ) -> list[torch.Tensor]:
        group_ids = y.detach() * (int(style.max().detach().item()) + 1) + style.detach()
        losses = []
        for group_id in group_ids.unique():
            mask = group_ids == group_id
            if mask.any():
                losses.append(per_sample_loss[mask].mean())
        return losses

    @classmethod
    def _group_worst_loss(
        cls,
        per_sample_loss: torch.Tensor,
        y: torch.Tensor,
        style: torch.Tensor,
    ) -> torch.Tensor:
        losses = cls._group_losses(per_sample_loss, y, style)
        if not losses:
            return per_sample_loss.mean()
        return torch.stack(losses).max()

    def _group_dro_loss(
        self,
        per_sample_loss: torch.Tensor,
        y: torch.Tensor,
        style: torch.Tensor,
    ) -> torch.Tensor:
        mode = str(self.config.get("loss", {}).get("group_dro_mode", "minibatch_max_surrogate"))
        if mode == "minibatch_max_surrogate":
            return self._group_worst_loss(per_sample_loss, y, style)
        if mode != "exponentiated_gradient":
            raise ValueError(f"Unknown loss.group_dro_mode: {mode!r}")
        num_styles = int(self.config.get("data", {}).get("num_styles", 2))
        num_classes = int(self.config["data"]["num_classes"])
        num_groups = num_classes * num_styles
        if self.group_dro_q is None:
            self.group_dro_q = torch.full(
                (num_groups,),
                1.0 / num_groups,
                device=per_sample_loss.device,
            )
        group_ids = y.detach() * num_styles + style.detach()
        present_ids = group_ids.unique()
        group_losses = []
        for group_id in present_ids:
            group_losses.append(per_sample_loss[group_ids == group_id].mean())
        stacked = torch.stack(group_losses)
        eta = float(self.config.get("loss", {}).get("group_dro_eta", 0.1))
        with torch.no_grad():
            self.group_dro_q[present_ids] *= torch.exp(eta * stacked.detach())
            self.group_dro_q /= self.group_dro_q.sum()
        return (self.group_dro_q[present_ids] * stacked).sum()

    @classmethod
    def _group_risk_variance(
        cls,
        per_sample_loss: torch.Tensor,
        y: torch.Tensor,
        style: torch.Tensor,
    ) -> torch.Tensor:
        losses = cls._group_losses(per_sample_loss, y, style)
        if len(losses) < 2:
            return torch.zeros((), device=per_sample_loss.device)
        return torch.stack(losses).var(unbiased=False)

    @staticmethod
    def _environment_risk_variance(
        per_sample_loss: torch.Tensor,
        environment_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Variance of mean risk across explicitly supplied environments.

        This keeps legacy REx configs backward compatible through
        ``rex_environment='group'`` while allowing domain/environment resources
        such as background style to be represented without silently folding the
        task label into the environment id.
        """

        if per_sample_loss.ndim != 1 or environment_ids.ndim != 1:
            raise ValueError("REx losses and environment ids must be one-dimensional")
        if per_sample_loss.shape[0] != environment_ids.shape[0]:
            raise ValueError("REx losses and environment ids must have equal length")
        losses = [
            per_sample_loss[environment_ids == environment_id].mean()
            for environment_id in torch.unique(environment_ids.detach())
        ]
        if len(losses) < 2:
            return torch.zeros((), device=per_sample_loss.device)
        return torch.stack(losses).var(unbiased=False)

    def _scheduled_value(self, loss_name: str, epoch: int) -> float:
        base = float(self.config.get("loss", {}).get(loss_name, 0.0))
        train_cfg = self.config.get("train", {})
        warmup = int(train_cfg.get("csd_warmup_epochs", 0))
        ramp = int(train_cfg.get("csd_ramp_epochs", 0))
        if epoch <= warmup:
            return 0.0
        if ramp <= 0:
            return base
        if epoch <= warmup + ramp:
            return base * float(epoch - warmup) / float(ramp)
        return base

    def _irm_weight(self, epoch: int) -> float:
        """Apply the explicitly configured IRM penalty after an optional warm-up.

        VIFE Eq. (18) does not prescribe annealing, so the RobustnessExtensions default is
        zero warm-up.  The option exists for a separately labelled IRMv1
        schedule and is always logged in the frozen config.
        """

        loss_cfg = self.config.get("loss", {})
        weight = float(loss_cfg.get("irm_weight", 0.0))
        anneal_epochs = int(loss_cfg.get("irm_anneal_epochs", 0))
        return 0.0 if epoch <= anneal_epochs else weight

    def _validation_score(self, val_metrics: Dict[str, Any]) -> float:
        train_cfg = self.config.get("train", {})
        acc_weight = float(train_cfg.get("val_score_acc_weight", 1.0))
        worst_weight = float(train_cfg.get("val_score_worst_group_weight", 0.5))
        cf_csd_weight = float(train_cfg.get("val_score_cf_csd_weight", 0.1))
        return (
            acc_weight * float(val_metrics.get("acc", 0.0))
            + worst_weight * float(val_metrics.get("worst_group_acc", 0.0))
            - cf_csd_weight * float(val_metrics.get("cf_csd", 0.0))
        )

    def _selection_metric(self, summary: Dict[str, Any]) -> float:
        metric_name = self.config.get("train", {}).get("save_best_metric")
        if not isinstance(metric_name, str) or not metric_name:
            raise ValueError("train.save_best_metric must be a non-empty explicit field.")
        if metric_name not in summary:
            raise KeyError(
                f"Configured save_best_metric={metric_name!r} is absent from validation summary. "
                "Test metrics are never used as a fallback."
            )
        value = summary[metric_name]
        if isinstance(value, bool) or not isinstance(value, Number):
            raise TypeError(
                f"Checkpoint metric {metric_name!r} must be numeric, got {type(value).__name__}."
            )
        if not math.isfinite(float(value)):
            raise ValueError(f"Checkpoint metric {metric_name!r} must be finite.")
        return float(value)

    def _selection_metadata(self, summary: Dict[str, Any]) -> Dict[str, Any]:
        if self.checkpoint_selection == LEXICOGRAPHIC_SELECTION_ID:
            return lexicographic_metadata(summary)
        metric_name = self.config.get("train", {}).get("save_best_metric")
        return {
            "selection_source": self.checkpoint_selection,
            "selection_metric": metric_name,
        }

    def _is_better_checkpoint(self, summary: Dict[str, Any], metric_value: float) -> bool:
        if self.checkpoint_selection == LEXICOGRAPHIC_SELECTION_ID:
            incumbent = self.best_summary if self.best_summary else None
            return is_lexicographic_better(summary, incumbent)
        return metric_value > self.best_metric

    def _save_last(self, epoch: int, summary: Dict[str, Any]) -> None:
        self._save_checkpoint("last.pt", epoch, summary)

    def _save_checkpoint(self, name: str, epoch: int, summary: Dict[str, Any]) -> None:
        path = self.output_dir / name
        torch.save(
            {
                "epoch": epoch,
                "config": self.config,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "summary": summary,
                "provenance": {
                    "git_commit": self.run_metadata.get("git_commit"),
                    "config_sha256": sha256_file(self.config_path),
                },
            },
            path,
        )

    def _run_final_test_evaluations(self, epoch: int) -> None:
        for checkpoint_key in ["best", "last"]:
            checkpoint_path = self.output_dir / f"{checkpoint_key}.pt"
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"Missing frozen checkpoint: {checkpoint_path}")
            checkpoint_sha256 = sha256_file(checkpoint_path)
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            self.model.load_state_dict(checkpoint["model"])
            test_metrics = self._evaluate_loader(self.loaders["test"])
            if sha256_file(checkpoint_path) != checkpoint_sha256:
                raise RuntimeError(
                    f"Frozen checkpoint changed during final evaluation: {checkpoint_path}"
                )
            final_summary = {
                **checkpoint.get("summary", {}),
                **{f"test_{k}": v for k, v in test_metrics.items()},
            }
            payload = to_jsonable(
                {
                    "artifact_type": "final_test_evaluation_v1",
                    "checkpoint_key": checkpoint_key,
                    "checkpoint": str(checkpoint_path),
                    "checkpoint_epoch": checkpoint.get("epoch"),
                    "checkpoint_sha256": checkpoint_sha256,
                    "checkpoint_git_commit": checkpoint.get("provenance", {}).get("git_commit"),
                    "selection_source": self.checkpoint_selection,
                    "split": "test",
                    "metrics": test_metrics,
                }
            )
            artifact_path = self.output_dir / f"final_eval_{checkpoint_key}.json"
            write_json_artifact(
                artifact_path,
                payload,
                git_commit=checkpoint.get("provenance", {}).get("git_commit"),
            )
            self.final_evaluations[checkpoint_key] = payload
            if checkpoint_key == "best":
                self.best_final_summary = final_summary
            else:
                self.last_final_summary = final_summary
            print(
                f"final_eval={checkpoint_key} | {self._format_summary(final_summary)}",
                flush=True,
            )
        self._write_summary(epoch)

    def _evaluate_loader(self, loader) -> Dict[str, Any]:
        return evaluate(self.model, self.channel, loader, self.device)

    def _write_summary(self, epoch: int) -> None:
        write_json(
            self.output_dir / "summary.json",
            to_jsonable(
                {
                    "summary_semantics_version": "v2_validation_selection_final_test_after_freeze",
                    "experiment_name": self.config.get("experiment_name", self.output_dir.name),
                    "seed": self.config.get("seed"),
                    "output_dir": str(self.output_dir),
                    "epoch": epoch,
                    "best_epoch": self.best_epoch,
                    "best_metric": self.best_metric,
                    "checkpoint_selection": self.checkpoint_selection,
                    "final_test_after_freeze": self.final_test_after_freeze,
                    "loaded_splits": sorted(self.loaders),
                    "best_summary": self.best_summary,
                    "last_summary": self.last_summary,
                    "best_final_summary": self.best_final_summary,
                    "last_final_summary": self.last_final_summary,
                    "final_evaluations": self.final_evaluations,
                    "config": self.config,
                }
            ),
        )

    @staticmethod
    def _format_summary(summary: Dict[str, Any]) -> str:
        keys = [
            "epoch",
            "train_loss",
            "train_acc",
            "train_clean_acc",
            "train_cf_acc",
            "train_cf_forward_executed",
            "train_cf_forward_batches",
            "train_always_cf_forward",
            "train_sample_latent_train",
            "train_lr",
            "val_score",
            "val_acc",
            "val_clean_acc",
            "val_cf_acc",
            "val_worst_group_acc",
            "test_acc",
            "test_clean_acc",
            "test_cf_acc",
            "test_cf_paired_awgn_acc",
            "test_cf_clean_prechannel_acc",
            "test_cf_worst_group_acc",
            "test_cf_flip_rate",
            "test_cf_paired_awgn_flip_rate",
            "test_cf_both_correct",
            "test_cf_acc_drop",
            "test_worst_group_acc",
            "test_pred_entropy",
            "test_pred_max_frac",
            "test_effect_csd",
            "test_cf_csd",
        ]
        parts = []
        for key in keys:
            if key in summary:
                value = summary[key]
                parts.append(f"{key}={value:.4f}" if isinstance(value, float) else f"{key}={value}")
        return " | ".join(parts)
