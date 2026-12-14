"""Isolate edited-view BatchNorm buffer updates, without freezing normalization."""

from contextlib import contextmanager
from torch.nn.modules.batchnorm import _BatchNorm


@contextmanager
def edited_batchnorm_statistics(model, policy: str):
    if policy not in {"shared", "factual_only"}:
        raise ValueError(f"Unknown edited_bn_policy: {policy!r}")
    if policy == "shared":
        yield
        return
    modules = [
        m
        for m in model.modules()
        if isinstance(m, _BatchNorm) and m.training and m.track_running_stats
    ]
    for module in modules:
        module.track_running_stats = False
    try:
        yield
    finally:
        for module in modules:
            module.track_running_stats = True
