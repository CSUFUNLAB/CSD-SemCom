#!/usr/bin/env python
"""Leakage-safe DFR-style task-head retraining on frozen representations."""

from __future__ import annotations

import argparse
import copy
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coupled_semantic_distortion.channels.factory import build_channel
from coupled_semantic_distortion.data.factory import build_loaders
from coupled_semantic_distortion.engine.evaluator import evaluate
from coupled_semantic_distortion.models.system import build_model
from coupled_semantic_distortion.utils.experiment import (
    append_jsonl,
    collect_run_metadata,
    to_jsonable,
    utc_now_iso,
    write_json,
)
from coupled_semantic_distortion.utils.seed import resolve_device, seed_everything


def group_key(y: torch.Tensor, style: torch.Tensor) -> list[Tuple[int, int]]:
    return [(int(label), int(s)) for label, s in zip(y.cpu().tolist(), style.cpu().tolist())]


@torch.no_grad()
def extract_representations(model, channel, loader, device: str):
    model.eval()
    features, labels, styles = [], [], []
    for batch in loader:
        out = model(batch["x"].to(device), channel, sample=False)
        features.append(out["z_hat"].detach().cpu())
        labels.append(batch["y"].detach().cpu())
        styles.append(batch["style"].detach().cpu())
    return torch.cat(features), torch.cat(labels), torch.cat(styles)


def stratified_fit_select(
    features: torch.Tensor,
    labels: torch.Tensor,
    styles: torch.Tensor,
    select_fraction: float,
    seed: int,
):
    by_group: Dict[Tuple[int, int], list[int]] = {}
    for index, key in enumerate(group_key(labels, styles)):
        by_group.setdefault(key, []).append(index)
    rng = random.Random(seed)
    fit_indices, select_indices = [], []
    for indices in by_group.values():
        rng.shuffle(indices)
        n_select = min(max(1, round(len(indices) * select_fraction)), max(1, len(indices) - 1))
        select_indices.extend(indices[:n_select])
        fit_indices.extend(indices[n_select:])
    if not fit_indices or not select_indices:
        raise ValueError(
            "DFR fit/select split is empty; validation groups need at least two samples."
        )
    fit = torch.tensor(sorted(fit_indices), dtype=torch.long)
    select = torch.tensor(sorted(select_indices), dtype=torch.long)
    return (
        (features[fit], labels[fit], styles[fit]),
        (features[select], labels[select], styles[select]),
    )


def sample_weights(
    y: torch.Tensor, style: torch.Tensor, counts: Counter, device: str
) -> torch.Tensor:
    keys = group_key(y, style)
    num_groups = max(1, len(counts))
    total = max(1, sum(counts.values()))
    return torch.tensor(
        [total / (num_groups * max(1, counts[key])) for key in keys],
        dtype=torch.float32,
        device=device,
    )


@torch.no_grad()
def head_metrics(
    head, features: torch.Tensor, labels: torch.Tensor, styles: torch.Tensor, device: str
):
    head.eval()
    pred = head(features.to(device)).argmax(dim=-1).cpu()
    acc = float((pred == labels).float().mean().item())
    group_acc = {}
    for key in sorted(set(group_key(labels, styles))):
        mask = (labels == key[0]) & (styles == key[1])
        group_acc[f"y={key[0]},style={key[1]}"] = float(
            (pred[mask] == labels[mask]).float().mean().item()
        )
    return {
        "acc": acc,
        "worst_group_acc": min(group_acc.values()),
        "group_acc": group_acc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Base checkpoint.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--select-fraction", type=float, default=0.5)
    parser.add_argument("--dfr-seed", type=int, default=20260716)
    parser.add_argument("--snr-db", type=float, default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument(
        "--selection-only",
        action="store_true",
        help="Fit/select on validation only, save a frozen DFR checkpoint, and do not load test.",
    )
    args = parser.parse_args()
    if not 0.0 < args.select_fraction < 1.0:
        raise ValueError("--select-fraction must lie strictly between zero and one.")

    checkpoint_path = Path(args.checkpoint)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = copy.deepcopy(ckpt["config"])
    seed_everything(args.dfr_seed)
    if args.snr_db is not None and "snr_db" in config.get("channel", {}):
        config["channel"]["snr_db"] = args.snr_db

    base_name = config.get("experiment_name", checkpoint_path.parent.name)
    config["experiment_name"] = f"{base_name}_dfr"
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else checkpoint_path.parent.with_name(f"{checkpoint_path.parent.name}_dfr")
    )
    config["output_dir"] = str(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)

    device = resolve_device(config.get("device", "auto"))
    loaders = build_loaders(config, requested_splits=(("val",) if args.selection_only else None))
    channel = build_channel(config).to(device)
    model = build_model(config).to(device)
    model.load_state_dict(ckpt["model"])

    val_features, val_y, val_style = extract_representations(model, channel, loaders["val"], device)
    fit, select = stratified_fit_select(
        val_features, val_y, val_style, args.select_fraction, args.dfr_seed
    )
    fit_x, fit_y, fit_style = fit
    select_x, select_y, select_style = select
    counts = Counter(group_key(fit_y, fit_style))
    fit_loader = DataLoader(
        TensorDataset(fit_x, fit_y, fit_style),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.dfr_seed),
    )

    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.task_head.parameters():
        parameter.requires_grad = True
    optimizer = torch.optim.AdamW(
        model.task_head.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    best_state = None
    best_key = (-float("inf"), -float("inf"), float("inf"))
    best_epoch = 0
    best_select = None
    for epoch in range(1, args.epochs + 1):
        model.task_head.train()
        total_loss, total_correct, total = 0.0, 0.0, 0
        for features, labels, styles in fit_loader:
            features, labels, styles = features.to(device), labels.to(device), styles.to(device)
            logits = model.task_head(features)
            weights = sample_weights(labels, styles, counts, device)
            loss = (F.cross_entropy(logits, labels, reduction="none") * weights).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * labels.numel()
            total_correct += float((logits.argmax(dim=-1) == labels).sum().item())
            total += labels.numel()
        select_metrics = head_metrics(model.task_head, select_x, select_y, select_style, device)
        record = {
            "epoch": epoch,
            "fit_loss": total_loss / max(1, total),
            "fit_acc": total_correct / max(1, total),
            **{f"select_{k}": v for k, v in select_metrics.items()},
        }
        append_jsonl(out_dir / "metrics.jsonl", record)
        key = (select_metrics["worst_group_acc"], select_metrics["acc"], -epoch)
        if key > best_key:
            best_key = key
            best_epoch = epoch
            best_select = select_metrics
            best_state = copy.deepcopy(model.task_head.state_dict())
        print(
            f"epoch={epoch} fit_loss={record['fit_loss']:.4f} "
            f"select_acc={select_metrics['acc']:.4f} "
            f"select_worst_group={select_metrics['worst_group_acc']:.4f}",
            flush=True,
        )

    assert best_state is not None and best_select is not None
    model.task_head.load_state_dict(best_state)
    # The RobustnessExtensions path freezes this selected head before a separately authorized
    # test opening.  The legacy path retains its historical post-selection test.
    test_metrics = None
    if not args.selection_only:
        test_metrics = evaluate(model, channel, loaders["test"], device)
    metadata = collect_run_metadata(ROOT)
    metadata.update(
        {
            "completed_utc": utc_now_iso(),
            "status": "complete",
            "selection_only": bool(args.selection_only),
            "loaded_splits": ["val"] if args.selection_only else ["train", "val", "test"],
        }
    )
    summary = {
        "experiment_name": config["experiment_name"],
        "seed": config.get("seed"),
        "output_dir": str(out_dir),
        "best_epoch": best_epoch,
        "best_metric": best_select["worst_group_acc"],
        "checkpoint_selection": "validation_only",
        "loaded_splits": ["val"] if args.selection_only else ["train", "val", "test"],
        "test_accessed": not args.selection_only,
        "selection_summary": {f"select_{k}": v for k, v in best_select.items()},
        "final_test_summary": (
            None if test_metrics is None else {f"test_{k}": v for k, v in test_metrics.items()}
        ),
        "config": config,
        "dfr": {
            "base_checkpoint": str(checkpoint_path),
            "representation": "z_hat",
            "source_split": "val",
            "fit_size": len(fit_y),
            "select_size": len(select_y),
            "select_fraction": args.select_fraction,
            "dfr_seed": args.dfr_seed,
            "selection_metric": "select_worst_group_acc_then_select_acc",
            "group_counts": {f"y={k[0]},style={k[1]}": v for k, v in sorted(counts.items())},
        },
    }
    torch.save(
        {
            "epoch": best_epoch,
            "config": config,
            "model": model.state_dict(),
            "summary": summary["final_test_summary"],
            "dfr": summary["dfr"],
            "provenance": {
                "git_commit": metadata.get("git_commit"),
                "git_status": metadata.get("git_status"),
            },
        },
        out_dir / "dfr.pt",
    )
    write_json(out_dir / "summary.json", to_jsonable(summary))
    write_json(out_dir / "metadata.json", to_jsonable(metadata))
    print(f"wrote DFR summary to {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
