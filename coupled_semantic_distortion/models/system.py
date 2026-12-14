from collections.abc import Sequence
from typing import Dict

import torch
from torch import nn

from .channel_codec import ChannelDecoder, ChannelEncoder
from .encoder import SemanticEncoder
from .task_heads import TaskHead


class CoupledSemanticCommunicationModel(nn.Module):
    def __init__(
        self,
        num_classes: int,
        semantic_dim: int = 64,
        channel_dim: int = 32,
        hidden_dim: int = 128,
        use_variational_encoder: bool = True,
        semantic_backbone: str = "small_cnn",
        pretrained_backbone: bool = False,
        task_head_feature_mask: Sequence[int] | None = None,
    ):
        super().__init__()
        self.semantic_encoder = SemanticEncoder(
            semantic_dim=semantic_dim,
            hidden_dim=hidden_dim,
            variational=use_variational_encoder,
            backbone=semantic_backbone,
            pretrained=pretrained_backbone,
        )
        self.channel_encoder = ChannelEncoder(semantic_dim, channel_dim, hidden_dim)
        self.channel_decoder = ChannelDecoder(channel_dim, semantic_dim, hidden_dim)
        self.task_head = TaskHead(
            semantic_dim,
            num_classes,
            hidden_dim,
            feature_mask_indices=task_head_feature_mask,
        )

    def forward(
        self,
        x: torch.Tensor,
        channel: nn.Module,
        sample: bool = True,
        channel_standard_noise: torch.Tensor | None = None,
        channel_standard_fading: torch.Tensor | None = None,
        latent_standard_noise: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        z, mu, logvar = self.semantic_encoder(
            x,
            sample=sample,
            latent_standard_noise=latent_standard_noise,
        )
        clean_logits = self.task_head(z)
        symbols = self.channel_encoder(z)
        if channel_standard_fading is not None:
            received = channel(
                symbols,
                standard_noise=channel_standard_noise,
                standard_fading=channel_standard_fading,
            )
        elif channel_standard_noise is None:
            received = channel(symbols)
        else:
            try:
                received = channel(symbols, standard_noise=channel_standard_noise)
            except TypeError as exc:
                raise TypeError(
                    "Explicit standard channel noise is only supported by compatible channels "
                    "(currently AWGN)."
                ) from exc
        z_hat = self.channel_decoder(received)
        recv_logits = self.task_head(z_hat)
        return {
            "z": z,
            "mu": mu,
            "logvar": logvar,
            "symbols": symbols,
            "received": received,
            "z_hat": z_hat,
            "clean_logits": clean_logits,
            "recv_logits": recv_logits,
        }


class MultiTaskCoupledSemanticCommunicationModel(nn.Module):
    """Stage-A student with separate, non-concatenated task heads."""

    def __init__(
        self,
        task_num_classes: Dict[str, int],
        semantic_dim: int = 64,
        channel_dim: int = 32,
        hidden_dim: int = 128,
        use_variational_encoder: bool = True,
        semantic_backbone: str = "small_cnn",
        pretrained_backbone: bool = False,
    ):
        super().__init__()
        if set(task_num_classes) != {"shape", "x_side", "y_side", "style"}:
            raise ValueError(f"Stage-A task heads must be exact four tasks, got {task_num_classes}")
        self.semantic_encoder = SemanticEncoder(
            semantic_dim=semantic_dim,
            hidden_dim=hidden_dim,
            variational=use_variational_encoder,
            backbone=semantic_backbone,
            pretrained=pretrained_backbone,
        )
        self.channel_encoder = ChannelEncoder(semantic_dim, channel_dim, hidden_dim)
        self.channel_decoder = ChannelDecoder(channel_dim, semantic_dim, hidden_dim)
        self.task_heads = nn.ModuleDict(
            {
                task: TaskHead(semantic_dim, int(classes), hidden_dim)
                for task, classes in task_num_classes.items()
            }
        )

    def forward(
        self,
        x: torch.Tensor,
        channel: nn.Module,
        sample: bool = True,
        channel_standard_noise: torch.Tensor | None = None,
        channel_standard_fading: torch.Tensor | None = None,
        latent_standard_noise: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor | Dict[str, torch.Tensor]]:
        z, mu, logvar = self.semantic_encoder(
            x,
            sample=sample,
            latent_standard_noise=latent_standard_noise,
        )
        clean_task_logits = {task: head(z) for task, head in self.task_heads.items()}
        symbols = self.channel_encoder(z)
        if channel_standard_fading is not None:
            received = channel(
                symbols,
                standard_noise=channel_standard_noise,
                standard_fading=channel_standard_fading,
            )
        elif channel_standard_noise is None:
            received = channel(symbols)
        else:
            try:
                received = channel(symbols, standard_noise=channel_standard_noise)
            except TypeError as exc:
                raise TypeError(
                    "Explicit paired channel noise requires a compatible AWGN channel."
                ) from exc
        z_hat = self.channel_decoder(received)
        recv_task_logits = {task: head(z_hat) for task, head in self.task_heads.items()}
        return {
            "z": z,
            "mu": mu,
            "logvar": logvar,
            "symbols": symbols,
            "received": received,
            "z_hat": z_hat,
            "clean_task_logits": clean_task_logits,
            "recv_task_logits": recv_task_logits,
            # Explicit backward-compatible main-task aliases.
            "clean_logits": clean_task_logits["shape"],
            "recv_logits": recv_task_logits["shape"],
        }


def build_model(config: Dict) -> CoupledSemanticCommunicationModel:
    data_cfg = config["data"]
    model_cfg = config["model"]
    task_heads = model_cfg.get("task_heads")
    if task_heads is not None:
        if not isinstance(task_heads, dict):
            raise TypeError("model.task_heads must be a mapping of task id to class count")
        return MultiTaskCoupledSemanticCommunicationModel(
            task_num_classes={str(k): int(v) for k, v in task_heads.items()},
            semantic_dim=int(model_cfg.get("semantic_dim", 64)),
            channel_dim=int(model_cfg.get("channel_dim", 32)),
            hidden_dim=int(model_cfg.get("hidden_dim", 128)),
            use_variational_encoder=bool(model_cfg.get("use_variational_encoder", True)),
            semantic_backbone=str(model_cfg.get("semantic_backbone", "small_cnn")),
            pretrained_backbone=bool(model_cfg.get("pretrained_backbone", False)),
        )
    return CoupledSemanticCommunicationModel(
        num_classes=int(data_cfg["num_classes"]),
        semantic_dim=int(model_cfg.get("semantic_dim", 64)),
        channel_dim=int(model_cfg.get("channel_dim", 32)),
        hidden_dim=int(model_cfg.get("hidden_dim", 128)),
        use_variational_encoder=bool(model_cfg.get("use_variational_encoder", True)),
        semantic_backbone=str(model_cfg.get("semantic_backbone", "small_cnn")),
        pretrained_backbone=bool(model_cfg.get("pretrained_backbone", False)),
        task_head_feature_mask=model_cfg.get("task_head_feature_mask"),
    )
