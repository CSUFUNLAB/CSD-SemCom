"""Analyze paired seed summaries, invalid-pair trends or GPU benchmark records."""

import argparse
import json
import math
import random
from functools import lru_cache
from pathlib import Path
from statistics import mean, stdev

import numpy as np

N_RESAMPLES = 100_000
# (RNG seed, increment for each successive metric, Python choice sampling).
PROTOCOLS = {
    "waterbirds": (19042, 0, True),
    "objectives": (19190, 0, True),
    "channel": (19191, 0, True),
    "oxford": (21037, 0, True),
    "contamination": (21500, 0, True),
    "no_group": (20260727, 1, False),
    "noise": (20260726, 1, False),
    "mat": (20260722 + 2 * 101, 1, False),
    "celeba_control": (20260725 + 6 * 101, 1, False),
    "bn_ce": (20261028, 0, False),
    "lowlabel": (20261028, 0, False),
    "rayleigh": (20261029, 0, False),
}
LEVELS = (0, 0.1, 0.25, 0.5)
COST_METRICS = ("seconds_per_step", "peak_memory_allocated_bytes", "energy_joules")


@lru_cache(maxsize=4)
def bootstrap_indices(size, seed, use_python):
    """Reuse the same seed resamples when the protocol shares them across metrics."""
    if use_python:
        rng = random.Random(seed)
        return np.fromiter(
            (rng.randrange(size) for _ in range(N_RESAMPLES * size)), dtype=np.int32
        ).reshape(N_RESAMPLES, size)
    return np.random.default_rng(seed).integers(size, size=(N_RESAMPLES, size))


def interval(values, protocol, metric_index=0):
    if len(values) < 3:
        return None
    seed, step, use_python = PROTOCOLS[protocol]
    indices = bootstrap_indices(len(values), seed + step * metric_index, use_python)
    draws = np.asarray(values, dtype=float)[indices].mean(axis=1)
    if use_python:
        return np.sort(draws)[[2500, 97500]].tolist()
    return np.quantile(draws, (0.025, 0.975)).tolist()


def contrast(treatment, control, protocol):
    """Both inputs are reports produced by scripts/summarize.py."""
    for key in ("dataset", "channel", "snr_db", "training_seeds", "draws_per_seed"):
        if treatment[key] != control[key]:
            raise ValueError(f"Cannot pair different {key}")
    seeds = treatment["training_seeds"]
    if seeds != list(range(42, 48)) or treatment["draws_per_seed"] != 5:
        raise ValueError("Paper comparisons require seeds 42 through 47 and five draws each")
    channel = treatment["channel"]
    metrics = [
        "acc",
        "worst_group_acc",
        f"cf_paired_{channel}_flip_rate",
        f"cf_paired_{channel}_both_correct",
    ]
    report = {key: treatment[key] for key in ("dataset", "channel", "snr_db", "training_seeds")}
    report.update(
        treatment=treatment["method_id"],
        control=control["method_id"],
        protocol=protocol,
        metrics={},
    )
    if protocol == "contamination":
        q = treatment.get("invalid_fraction")
        if q not in LEVELS or q != control.get("invalid_fraction"):
            raise ValueError("Use both conditions at the same declared contamination level")
        report["invalid_fraction"] = q
    for i, metric in enumerate(metrics):

        def scores(arm):
            by_seed = {int(k): v for k, v in arm["metrics"][metric]["per_seed_pct"].items()}
            if sorted(by_seed) != seeds or not all(0 <= v <= 100 for v in by_seed.values()):
                raise ValueError(f"Invalid percentages or training seeds for {metric}")
            return by_seed

        a, b = scores(treatment), scores(control)
        delta = [a[s] - b[s] for s in seeds]
        sign = -1 if metric.endswith("_flip_rate") else 1
        report["metrics"][metric] = dict(
            per_seed_pp=dict(zip(seeds, delta)),
            mean_pp=mean(delta),
            sample_sd_pp=stdev(delta),
            ci95_pp=interval(delta, protocol, i),
            favorable_seeds=sum(sign * v > 0 for v in delta),
        )
    return report


def slopes(reports):
    """Fit a line with an intercept per seed before resampling slopes across seeds."""
    if len(reports) != len(LEVELS) or tuple(r["invalid_fraction"] for r in reports) != LEVELS:
        raise ValueError("Order the contrasts at 0, 10, 25 and 50 percent invalid pairs")
    for r in reports:
        if r["protocol"] != "contamination" or r["training_seeds"] != list(range(42, 48)):
            raise ValueError("Expected contamination reports for seeds 42 through 47")
        for key in ("dataset", "channel", "snr_db", "treatment", "control"):
            if r[key] != reports[0][key]:
                raise ValueError(f"Cannot pool different {key}")
    x = np.asarray(LEVELS) - np.mean(LEVELS)
    output = {}
    for metric in reports[0]["metrics"]:
        # A percentage point per percentage point equals a fraction per fraction.
        y = (
            np.asarray(
                [
                    [
                        float(v)
                        for _, v in sorted(
                            r["metrics"][metric]["per_seed_pp"].items(), key=lambda p: int(p[0])
                        )
                    ]
                    for r in reports
                ]
            )
            / 100
        )
        if y.shape != (4, 6) or not np.isfinite(y).all():
            raise ValueError("Expected four finite contrasts per seed")
        fitted = ((x @ y) / (x @ x)).tolist()
        output[metric] = dict(
            mean_slope=mean(fitted),
            ci95=interval(fitted, "contamination"),
            slopes_by_seed=dict(zip(range(42, 48), fitted)),
        )
    return output


def training_cost(rows):
    """Compare means of three repeats. Timing covers the first-epoch warmup policy."""
    methods = ("task_only", "matched_pair_exposure_control", "gdro_csd")
    values = {}
    for method in methods:
        subset = [r for r in rows if r["method"] == method]
        if sorted(r["repeat"] for r in subset) != [1, 2, 3]:
            raise ValueError(f"Expected repeats 1, 2 and 3 for {method}")
        if any(not math.isfinite(r[k]) or r[k] <= 0 for r in subset for k in COST_METRICS):
            raise ValueError(f"Nonpositive or invalid measurements for {method}")
        values[method] = {k: mean(r[k] for r in subset) for k in COST_METRICS}
    task, matched, csd = [values[m] for m in methods]
    return dict(
        mean_measurements=values,
        paired_over_task={k: matched[k] / task[k] for k in COST_METRICS},
        csd_vs_matched_percent={k: 100 * (csd[k] / matched[k] - 1) for k in COST_METRICS},
        epoch=1,
        pair_loss_weight=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    pair = sub.add_parser("compare", help="Subtract control from treatment after matching seeds")
    pair.add_argument("--protocol", choices=sorted(PROTOCOLS), required=True)
    pair.add_argument("treatment", type=Path)
    pair.add_argument("control", type=Path)
    trend = sub.add_parser(
        "slopes", help="Pass four contamination contrasts in ascending level order"
    )
    trend.add_argument("files", type=Path, nargs=4)
    sub.add_parser("cost", help="Analyze cost_records.json").add_argument("records", type=Path)
    args = parser.parse_args()

    def load(p):
        return json.loads(p.read_text(encoding="utf-8-sig"))

    try:
        if args.action == "compare":
            result = contrast(load(args.treatment), load(args.control), args.protocol)
        elif args.action == "slopes":
            result = slopes([load(p) for p in args.files])
        else:
            result = training_cost(load(args.records))
        print(json.dumps(result, indent=2, allow_nan=False))
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
