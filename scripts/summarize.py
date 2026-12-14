"""Summarize five test draws per training seed for a single experimental condition."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

SEEDS = set(range(42, 48))
DRAWS = set(range(42001, 42006))
METRICS = ["acc", "worst_group_acc", "cf_paired_awgn_flip_rate", "cf_paired_awgn_both_correct"]


def from_draws(rows, metrics, key):
    """Give each draw equal weight within a seed. Reject missing or repeated draws."""
    groups = defaultdict(dict)
    for row in rows:
        ident, draw = key(row), int(row["draw"])
        if draw in groups[ident]:
            raise ValueError(f"Repeated draw {draw} for {ident}")
        groups[ident][draw] = row
    result = {}
    for ident, group in groups.items():
        if set(group) != DRAWS:
            raise ValueError(f"Expected exactly draws 42001–42005 for {ident}")
        result[ident] = {}
        for metric in metrics:
            values = [float(row[metric]) for row in group.values()]
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
                raise ValueError(f"Expected a fraction for {metric} in {ident}")
            result[ident][metric] = mean(values)
    return result


def summarize(directories):
    rows = []
    condition = None
    seen = set()
    for folder in directories:
        model = None
        for draw in sorted(DRAWS):
            path = folder / f"test_{draw}.json"
            planned = folder / "evaluation" / f"draw_{draw}.json"
            if path.exists() and planned.exists():
                raise ValueError(f"Ambiguous draw locations in {folder}")
            if planned.exists():
                path = planned
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["split"] != "test" or record["channel_noise_seed"] != draw:
                raise ValueError(f"Split or draw mismatch in {path}")
            metrics = record["metrics"]
            channels = [c for c in ("awgn", "rayleigh") if metrics.get(f"cf_paired_{c}_available")]
            if len(channels) != 1 or record["snr_db"] is None:
                raise ValueError(
                    f"Expected paired AWGN or Rayleigh metrics and an explicit SNR in {path}"
                )
            if not record.get("dataset") or not record.get("method_id"):
                raise ValueError(f"Dataset and method are required in {path}")
            current = (
                record.get("dataset"),
                record.get("method_id"),
                channels[0],
                record.get("condition_id"),
                record.get("invalid_fraction"),
                float(record["snr_db"]),
            )
            if not math.isfinite(current[-1]):
                raise ValueError(f"Invalid SNR in {path}")
            if condition is not None and current != condition:
                raise ValueError("Use one dataset, method, channel and SNR per summary")
            condition = current
            seed = record["data_seed"]
            checkpoint = record["checkpoint_sha256"]
            identity = (seed, checkpoint, record.get("data_config"))
            if not checkpoint or (model is not None and model != identity):
                raise ValueError(f"Mixed seed, checkpoint or data configuration in {folder}")
            model = identity
            rows.append({**metrics, "seed": seed, "draw": draw})
        if seed in seen:
            raise ValueError(f"Training seed {seed} is present in more than one directory")
        seen.add(seed)

    if not rows:
        raise ValueError("Supply at least one run directory")
    dataset, method, channel, condition_id, invalid_fraction, snr = condition
    metrics = [name.replace("awgn", channel) for name in METRICS]
    seeds = from_draws(rows, metrics, lambda r: r["seed"])
    report = {
        "dataset": dataset,
        "method_id": method,
        "channel": channel,
        "snr_db": snr,
        "condition_id": condition_id,
        "invalid_fraction": invalid_fraction,
        "draws_per_seed": len(DRAWS),
        "training_seeds": sorted(seeds),
        "metrics": {},
    }
    for metric in metrics:
        scores = {s: 100 * seeds[s][metric] for s in sorted(seeds)}
        summary = {"per_seed_pct": scores, "mean_pct": mean(scores.values())}
        if len(scores) > 1:
            summary["sample_sd_pp"] = stdev(scores.values())
        report["metrics"][metric] = summary
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="One directory per training seed")
    args = parser.parse_args()
    try:
        print(json.dumps(summarize(args.runs), indent=2, allow_nan=False))
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
