"""Materialize a portable experiment, including any required split manifests."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CATALOG = ROOT / "configs/experiments.json"
EXAMPLE = "synthetic/shapes_matched_u_cfc1_awgn_seed42_snr8"
SEED_TEMPLATES = (
    "waterbirds/",
    "oxford/",
    "awgn/waterbirds_primary_matrix/",
    "awgn/oxford_pets_dtd_breed37_formal/",
    "awgn/no_group_control_formal/",
    "awgn/celeba_formal/",
    "awgn/consistency_location/",
    "awgn/noise_coupling/",
    "awgn/weak_pairs_formal/",
    "awgn/mask_robustness_formal/",
    "awgn/pair_contamination_formal/",
    "awgn/vife_waterbirds_formal/",
    "awgn/vife_colored_mnist_formal/",
    "synthetic/",
)


def _write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def prepare(experiment, datasets, output, artifact_root=None, seed=None, repeat=None):
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    if experiment not in catalog:
        raise ValueError("Unknown experiment. Use --list for exact identifiers.")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    c = catalog[experiment]
    datasets = str(Path(datasets).resolve())
    artifacts = str(Path(artifact_root).resolve()) if artifact_root else None
    is_afr = "afr" in c
    if not is_afr and "${ARTIFACT_ROOT}" in json.dumps(c) and artifacts is None:
        raise ValueError(
            "Supply --artifact-root for inferred groups or logits. See docs/REPRODUCE.md."
        )
    if seed is not None and seed != c.get("seed"):
        if not experiment.startswith(SEED_TEMPLATES) or seed not in range(42, 48):
            raise ValueError("Select a seed-specific catalog entry for this experiment.")
        c["seed"] = seed
        c["experiment_name"] = c["experiment_name"].replace("seed42", f"seed{seed}")
        if experiment.startswith("awgn/celeba_formal/"):
            for key in ("mat_heldout_logits_path", "group_style_artifact_path"):
                if key in c["loss"]:
                    c["loss"][key] = c["loss"][key].replace("seed42", f"seed{seed}")
    if repeat is not None:
        if not experiment.startswith("cost/") or repeat not in (1, 2, 3):
            raise ValueError("Use --repeat 1, 2 or 3 only for timing recipes.")
        c["experiment_name"] = c["experiment_name"].replace("repeat1", f"repeat{repeat}")
        c["method"]["cost_repeat"] = repeat
    regenerate = experiment.startswith("awgn/pair_contamination_formal/") and c["seed"] != 42
    if regenerate:
        c["data"].pop("train_counterfactual_assignment_manifest")
    output.mkdir(parents=True)
    if is_afr:
        # The adapter trains stage one itself, so both destinations must be fresh.
        stage = next(
            k
            for k, v in catalog.items()
            if k.startswith("awgn/standalone_baselines_afr_formal_stage1/")
            and v["seed"] == c["seed"]
        )
        stage_path = prepare(stage, datasets, output / "stage1")
        c["afr"]["stage1_config"] = str(stage_path)
        c["afr"]["stage1_checkpoint"] = str(stage_path.parent / "run/last.pt")

    def convert(v):
        if isinstance(v, dict):
            return {k: convert(x) for k, x in v.items()}
        if isinstance(v, list):
            return [convert(x) for x in v]
        if not isinstance(v, str):
            return v
        v = v.replace("${DATA_ROOT}", datasets).replace("${OUTPUT_DIR}", str(output))
        if artifacts:
            v = v.replace("${ARTIFACT_ROOT}", artifacts)
        if v.startswith("asset:"):
            name = v.removeprefix("asset:")
            if Path(name).name != name or not name.endswith(".json.gz"):
                raise ValueError("Invalid asset name")
            target = output / name.removesuffix(".gz")
            with gzip.open(ROOT / "data" / name, "rt", encoding="utf-8") as source:
                _write(target, convert(json.load(source)))
            return str(target)
        return v

    c = convert(c)
    if regenerate:
        from scripts.contamination import assignment_payload

        level = c["data"]["train_counterfactual_invalid_fraction"]
        manifest = assignment_payload(c, level, c["seed"])
        target = output / f"waterbirds_q{round(level*100):03d}_seed{c['seed']}.json"
        _write(target, manifest)
        c["data"]["train_counterfactual_assignment_manifest"] = str(target)
    for split in ("train", "val", "test"):
        key = split + "_manifest"
        if key in c["data"]:
            digest = hashlib.sha256(Path(c["data"][key]).read_bytes()).hexdigest()
            c["data"][key + "_sha256"] = digest
    _write(output / "config.json", c)
    return output / "config.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    tasks = parser.add_mutually_exclusive_group()
    tasks.add_argument("--experiment", help="Full experiment ID from --list")
    tasks.add_argument(
        "--example", action="store_true", help="SyntheticShapes pair JS, 8 dB, no image files"
    )
    parser.add_argument("--datasets")
    parser.add_argument("--output")
    parser.add_argument("--artifact-root")
    parser.add_argument("--seed", type=int, choices=range(42, 48))
    parser.add_argument("--repeat", type=int, choices=range(1, 4))
    args = parser.parse_args()
    if args.list:
        print("\n".join(json.loads(CATALOG.read_text(encoding="utf-8"))))
        return
    if args.example:
        args.experiment = EXAMPLE
        args.datasets = args.datasets or "."
    if not all([args.experiment, args.datasets, args.output]):
        parser.error("--experiment, --datasets and --output are required")
    print(
        prepare(
            args.experiment, args.datasets, args.output, args.artifact_root, args.seed, args.repeat
        )
    )


if __name__ == "__main__":
    main()
