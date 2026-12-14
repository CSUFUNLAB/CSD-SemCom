"""Prepare, run and summarize core experiments without precomputed result targets."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prepare import prepare
from scripts.analyze import PROTOCOLS, interval

SEEDS = list(range(42, 48))
DRAWS = list(range(42001, 42006))
METRICS = ("acc", "worst_group_acc", "cf_paired_awgn_flip_rate", "cf_paired_awgn_both_correct")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def config_digest(config):
    return hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def unique(values, name):
    if not values or len(set(values)) != len(values):
        raise ValueError(f"{name} must be nonempty and unique")


def make_plan(dataset, suite, seeds, datasets, output, device="auto"):
    unique(seeds, "seeds")
    if not set(seeds).issubset(SEEDS):
        raise ValueError("Choose training seeds 42 through 47")
    seeds = sorted(seeds)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh plan directory: {output}")
    catalog = read(ROOT / "configs/experiments.json")
    methods = [k for k in catalog if k.startswith(dataset + "/")]
    if suite == "matched":
        methods = [dataset + "/matched_exposure", dataset + "/csd"]
    output.mkdir(parents=True)
    plan = {
        "format": "csd_core_plan_v1",
        "dataset": dataset,
        "suite": suite,
        "seeds": seeds,
        "draws": DRAWS,
        "methods": methods,
        "runs": [],
        "evaluation_override": None,
        "evaluation_override_sha256": None,
    }
    for method in methods:
        for seed in seeds:
            path = prepare(method, datasets, output / method.split("/")[1] / f"seed{seed}")
            c = read(path)
            # Runtime identity and evaluation scheduling only; saved science settings remain.
            c["seed"] = seed
            c["device"] = device
            c["experiment_name"] = method.replace("/", "_") + f"_seed{seed}"
            c.setdefault("train", {})["final_test_after_freeze"] = False
            path.write_text(json.dumps(c, indent=2) + "\n", encoding="utf-8")
            plan["runs"].append(
                {
                    "method": method,
                    "seed": seed,
                    "config": str(path),
                    "config_sha256": digest(path),
                    "checkpoint": str(Path(c["output_dir"]) / "best.pt"),
                }
            )
    if dataset == "oxford":
        p = prepare("evaluation/oxford_full", datasets, output / "evaluation_only")
        plan["evaluation_override"] = str(p)
        plan["evaluation_override_sha256"] = digest(p)
    write_new(output / "plan.json", plan)
    return output / "plan.json"


def verify_artifact(path, entry):
    path = Path(path)
    if (
        not isinstance(entry, dict)
        or entry.get("sha256") != digest(path)
        or entry.get("size_bytes") != path.stat().st_size
        or Path(entry.get("path", "")).resolve() != path.resolve()
    ):
        raise ValueError(f"File differs from its recorded artifact metadata: {path}")


def paired_interval(differences, dataset="waterbirds"):
    # All five channel draws have already been averaged within each training seed.
    return interval(differences, dataset)


def load_plan(path):
    p = read(path)
    if p.get("format") != "csd_core_plan_v1":
        raise ValueError("Unsupported plan format")
    unique(p["seeds"], "seeds")
    unique(p["draws"], "draws")
    unique(p["methods"], "methods")
    if p["draws"] != DRAWS:
        raise ValueError("This core protocol requires draws 42001–42005")
    catalog = read(ROOT / "configs/experiments.json")
    dataset = p["dataset"]
    if dataset not in ("waterbirds", "oxford") or p["suite"] not in ("matched", "all"):
        raise ValueError("Unknown dataset or suite")
    expected_methods = (
        {dataset + "/matched_exposure", dataset + "/csd"}
        if p["suite"] == "matched"
        else {k for k in catalog if k.startswith(dataset + "/")}
    )
    if set(p["methods"]) != expected_methods:
        raise ValueError("Unexpected methods for the selected dataset and suite")
    if (dataset == "oxford") != bool(p.get("evaluation_override")):
        raise ValueError("Only Oxford requires the separate test override")
    wanted = {(m, s) for m in p["methods"] for s in p["seeds"]}
    keys = [(r["method"], r["seed"]) for r in p["runs"]]
    if len(keys) != len(set(keys)) or set(keys) != wanted:
        raise ValueError("Missing or duplicate method/seed runs")
    for r in p["runs"]:
        if digest(r["config"]) != r["config_sha256"]:
            raise ValueError("Prepared configuration changed after planning")
        c = read(r["config"])
        template = catalog[r["method"]]
        if (
            c["method"]["id"] != template["method"]["id"]
            or c["data"]["name"] != template["data"]["name"]
            or c["loss"] != template["loss"]
            or c["experiment_name"] != r["method"].replace("/", "_") + f"_seed{r['seed']}"
            or c["train"]["final_test_after_freeze"] is not False
        ):
            raise ValueError("Run identity or loss does not match its method")
        if c["seed"] != r["seed"] or c["channel"] != {"name": "awgn", "snr_db": 8.0}:
            raise ValueError("Run seed/channel does not match this protocol")
        if Path(r["checkpoint"]).resolve() != (Path(c["output_dir"]) / "best.pt").resolve():
            raise ValueError("Checkpoint path must be the configured validation-selected best.pt")
    override = p.get("evaluation_override")
    if override and digest(override) != p["evaluation_override_sha256"]:
        raise ValueError("Evaluation manifest configuration changed")
    if override:
        data = read(override)["data"]
        if digest(data["test_manifest"]) != data["test_manifest_sha256"]:
            raise ValueError("Test manifest content changed after preparation")
    return p


def completed_run(run):
    config = read(run["config"])
    directory = Path(run["checkpoint"]).parent
    metadata = read(directory / "metadata.json")
    summary = read(directory / "summary.json")
    if (
        metadata.get("status") != "complete"
        or summary.get("epoch") != config["train"]["epochs"]
        or summary.get("seed") != run["seed"]
        or summary.get("checkpoint_selection") != "validation_only"
        or config_digest(summary.get("config")) != config_digest(config)
    ):
        raise ValueError(f"Incomplete or mismatched training run: {directory}")
    for filename in ("best.pt", "summary.json"):
        path = directory / filename
        matches = [
            a
            for a in metadata.get("artifacts", [])
            if Path(a.get("path", "")).resolve() == path.resolve()
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected a unique recorded artifact: {path}")
        verify_artifact(path, matches[0])
    return config


def eval_path(run, draw):
    return Path(run["config"]).parent / "evaluation" / f"draw_{draw}.json"


def commands(plan, stage, device):
    for run in plan["runs"]:
        if stage == "train":
            yield run, None, [sys.executable, str(ROOT / "train.py"), "--config", run["config"]]
        else:
            for draw in plan["draws"]:
                command = [
                    sys.executable,
                    str(ROOT / "evaluate.py"),
                    "--checkpoint",
                    run["checkpoint"],
                    "--split",
                    "test",
                    "--snr-db",
                    "8",
                    "--channel-noise-seed",
                    str(draw),
                    "--device",
                    device,
                    "--out",
                    str(eval_path(run, draw)),
                ]
                if plan.get("evaluation_override"):
                    command += ["--data-config", plan["evaluation_override"]]
                yield run, draw, command


def execute(plan_path, stage, device="auto", dry_run=False):
    plan = load_plan(plan_path)
    jobs = list(commands(plan, stage, device))
    if not dry_run:
        checked_runs = set()
        for run, draw, _ in jobs:
            if stage == "train":
                run_dir = Path(run["checkpoint"]).parent
                if run_dir.exists() and any(run_dir.iterdir()):
                    raise FileExistsError(f"Refusing to mix runs: {run_dir}")
            else:
                if not Path(run["checkpoint"]).is_file():
                    raise FileNotFoundError(run["checkpoint"])
                if run["config"] not in checked_runs:
                    completed_run(run)
                    checked_runs.add(run["config"])
                if eval_path(run, draw).exists():
                    raise FileExistsError(f"Refusing to overwrite {eval_path(run, draw)}")
    for run, draw, command in jobs:
        print(subprocess.list2cmdline(command), flush=True)
        if dry_run:
            continue
        log = Path(run["config"]).parent / (f"evaluate_{draw}.log" if draw else "train.log")
        with log.open("x", encoding="utf-8") as f:
            subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)


def aggregate(plan_path, output):
    plan = load_plan(plan_path)
    unique_hashes = set()
    seed_means = {}
    rows = []
    provenance = []
    collapse_records = []
    for run in plan["runs"]:
        config = completed_run(run)
        cp_hash = digest(run["checkpoint"])
        if cp_hash in unique_hashes:
            raise ValueError("The same checkpoint was reused for distinct training runs")
        unique_hashes.add(cp_hash)
        paths = sorted(
            p
            for p in (Path(run["config"]).parent / "evaluation").glob("draw_*.json")
            if not p.name.endswith(".json.sha256.json")
        )
        expected_paths = {eval_path(run, d).resolve() for d in plan["draws"]}
        if {p.resolve() for p in paths} != expected_paths:
            raise ValueError("Missing or unexpected draw files; no partial aggregation")
        values = {m: [] for m in METRICS}
        for draw in plan["draws"]:
            file = eval_path(run, draw)
            sidecar = file.with_suffix(".json.sha256.json")
            if not sidecar.is_file():
                raise ValueError(f"Missing evaluation checksum: {file}")
            verify_artifact(file, read(sidecar).get("artifact"))
            a = read(file)
            if (
                a.get("artifact_type") != "external_evaluation_v2"
                or a.get("split") != "test"
                or a.get("data_seed") != run["seed"]
                or a.get("channel_noise_seed") != draw
                or a.get("checkpoint_sha256") != cp_hash
                or a.get("checkpoint_config_sha256") != config_digest(config)
                or Path(a.get("checkpoint", "")).resolve() != Path(run["checkpoint"]).resolve()
                or a.get("effective_channel") != {"name": "awgn", "snr_db": 8.0}
            ):
                raise ValueError(f"Mixed run, split or channel population: {file}")
            if a.get("data_config") != plan.get("evaluation_override"):
                raise ValueError(f"Wrong evaluation override: {file}")
            if a.get("data_config_sha256") != plan.get("evaluation_override_sha256"):
                raise ValueError(f"Changed evaluation override: {file}")
            expected_manifest = (
                read(plan["evaluation_override"])["data"]["test_manifest_sha256"]
                if plan.get("evaluation_override")
                else None
            )
            if a.get("evaluation_manifest_sha256") != expected_manifest:
                raise ValueError(f"Changed evaluation manifest: {file}")
            metrics = a["metrics"]
            if not isinstance(metrics.get("collapse"), bool):
                raise ValueError(f"Missing or invalid collapse diagnostic: {file}")
            collapse_records.append(
                {
                    "method": run["method"],
                    "seed": run["seed"],
                    "draw": draw,
                    "collapse": metrics["collapse"],
                }
            )
            if metrics.get("cf_paired_awgn_available") is not True:
                raise ValueError("Paired-AWGN metrics unavailable")
            for metric in METRICS:
                value = metrics[metric]
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or not 0 <= value <= 1
                ):
                    raise ValueError(f"Invalid metric {metric} in {file}")
                values[metric].append(value)
            provenance.append(
                {"file": str(file), "sha256": digest(file), "checkpoint_sha256": cp_hash}
            )
        means = {m: statistics.mean(v) for m, v in values.items()}
        seed_means.setdefault(run["method"], {})[str(run["seed"])] = means
        rows.append({"method": run["method"], "seed": run["seed"], **means})
    summary = {}
    for method, per_seed in seed_means.items():
        summary[method] = {}
        for metric in METRICS:
            v = [per_seed[str(s)][metric] for s in plan["seeds"]]
            summary[method][metric] = {
                "mean": statistics.mean(v),
                "sample_std": statistics.stdev(v) if len(v) > 1 else None,
            }
    contrast = {}
    control = plan["dataset"] + "/matched_exposure"
    treatment = plan["dataset"] + "/csd"
    if control in seed_means and treatment in seed_means:
        for m in METRICS:
            v = [
                seed_means[treatment][str(s)][m] - seed_means[control][str(s)][m]
                for s in plan["seeds"]
            ]
            contrast[m] = {
                "mean_difference": statistics.mean(v),
                "sample_std_difference": statistics.stdev(v) if len(v) > 1 else None,
                "paired_bootstrap_95_ci": paired_interval(v, plan["dataset"]),
                "per_seed_difference": dict(zip(map(str, plan["seeds"]), v)),
            }
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh summary directory: {output}")
    output.mkdir(parents=True)
    report = {
        "format": "csd_core_summary_v1",
        "plan_sha256": digest(plan_path),
        "unit": "fraction; multiply by 100 for percent or percentage points",
        "statistical_unit": "training seed after within-seed averaging of five channel draws",
        "n_seeds": len(plan["seeds"]),
        "single_seed_smoke_only": len(plan["seeds"]) == 1,
        "bootstrap": {
            "unit": "paired training seed",
            "resamples": 100000,
            "rng": "random.Random",
            "seed": PROTOCOLS[plan["dataset"]][0],
            "method": "percentile",
            "minimum_seeds": 3,
        },
        "seed_means": seed_means,
        "summary": summary,
        "csd_minus_matched": contrast,
        "collapse_draw_count": sum(x["collapse"] for x in collapse_records),
        "collapse_by_draw": collapse_records,
        "input_provenance": provenance,
    }
    write_new(output / "summary.json", report)
    with (output / "seed_means.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "seed", *METRICS])
        writer.writeheader()
        writer.writerows(rows)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    q = sub.add_parser("prepare")
    q.add_argument("--dataset", choices=["waterbirds", "oxford"], required=True)
    q.add_argument("--suite", choices=["matched", "all"], default="matched")
    q.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    q.add_argument("--datasets", required=True)
    q.add_argument("--output", required=True)
    q.add_argument("--device", default="auto")
    for name in ["train", "evaluate"]:
        q = sub.add_parser(name)
        q.add_argument("--plan", required=True)
        if name == "evaluate":
            q.add_argument("--device", default="auto")
        q.add_argument("--dry-run", action="store_true")
    q = sub.add_parser("aggregate")
    q.add_argument("--plan", required=True)
    q.add_argument("--output", required=True)
    a = p.parse_args()
    if a.stage == "prepare":
        print(make_plan(a.dataset, a.suite, a.seeds, a.datasets, a.output, a.device))
    elif a.stage == "aggregate":
        result = aggregate(a.plan, a.output)
        print(json.dumps(result["summary"], indent=2))
    else:
        execute(a.plan, a.stage, getattr(a, "device", "auto"), a.dry_run)


if __name__ == "__main__":
    main()
