from collections import defaultdict
from typing import Any, Dict, Tuple

import torch


@torch.no_grad()
def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    pred = logits.argmax(dim=-1)
    return (pred == targets).float().mean().item()


@torch.no_grad()
def group_accuracy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    styles: torch.Tensor,
) -> Tuple[float, Dict[str, float]]:
    pred = logits.argmax(dim=-1)
    buckets = defaultdict(list)
    for p, y, s in zip(pred.cpu().tolist(), targets.cpu().tolist(), styles.cpu().tolist()):
        buckets[f"y={y},style={s}"].append(float(p == y))
    values = {k: sum(v) / max(1, len(v)) for k, v in buckets.items()}
    worst = min(values.values()) if values else 0.0
    return worst, values


@torch.no_grad()
def prediction_summary(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int | None = None,
    collapse_threshold: float = 0.95,
) -> Dict[str, Any]:
    """Summarize prediction balance and per-class behavior.

    A low CSD loss is not useful if the model collapses to one class. This
    summary keeps that failure mode visible in CSVs and plots.
    """
    pred = logits.argmax(dim=-1).cpu()
    targets = targets.cpu()
    if num_classes is None:
        num_classes = int(max(logits.shape[-1], int(targets.max().item()) + 1))
    counts = torch.bincount(pred, minlength=num_classes).float()
    total = counts.sum().clamp_min(1.0)
    hist = counts / total
    nonzero = hist[hist > 0]
    entropy = float(-(nonzero * nonzero.log()).sum().item())
    max_frac = float(hist.max().item()) if hist.numel() else 0.0

    class_acc: Dict[str, float] = {}
    for class_id in range(num_classes):
        mask = targets == class_id
        if mask.any():
            class_acc[f"class={class_id}"] = float(
                (pred[mask] == targets[mask]).float().mean().item()
            )
        else:
            class_acc[f"class={class_id}"] = 0.0
    worst_class = min(class_acc.values()) if class_acc else 0.0
    return {
        "pred_hist": [float(x) for x in hist.tolist()],
        "pred_entropy": entropy,
        "pred_max_frac": max_frac,
        "collapse": bool(max_frac >= collapse_threshold),
        "class_acc": class_acc,
        "worst_class_acc": worst_class,
    }


class AverageMeter:
    def __init__(self) -> None:
        self.total = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.total += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.total / max(1, self.count)


def detach_to_float_dict(values: Dict[str, torch.Tensor]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for key, value in values.items():
        if torch.is_tensor(value):
            out[key] = float(value.detach().cpu().item())
        else:
            out[key] = float(value)
    return out
