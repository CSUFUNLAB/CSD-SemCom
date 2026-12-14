# Additional experiments

Use [the plan workflow](REPRODUCE.md) for the main Waterbirds and Oxford-Pets–DTD comparisons. For other experiments, use `prepare.py` to expand the recipes in [the catalog](../configs/experiments.json). Run all commands from the repository root. Shell loops below use Bash.

## Find a recipe

```bash
python prepare.py --list
python prepare.py --help
```

A catalog entry specifies a training configuration, an evaluation override or a timing recipe. Catalog size does not count independent experiments. Some studies have a separate entry per seed. For those studies, choose the exact identifier containing the seed. For families in `SEED_TEMPLATES` in [prepare.py](../prepare.py), select a training seed from 42 to 47 with `--seed` even if the template name includes `seed42`. Each run needs a fresh directory.

| Question | Catalog prefix or script |
| --- | --- |
| How does paired supervision compare with direct edited CE? | `waterbirds/`, `oxford/`, `bn_ce/` |
| How does CSD compare with methods using different resources? | `awgn/recent_baselines_formal/`, `awgn/standalone_baselines_formal/`, `scripts/run_afr.py`, `scripts/run_posthoc.py` |
| How much does CSD add without group reweighting? | Compare `csd_only` from `awgn/recent_baselines_formal/` to `awgn/no_group_control_formal/` |
| What happens when task content changes? | `awgn/pair_contamination_formal/`, `awgn/mask_robustness_formal/` |
| How do weaker pairs behave? | `awgn/weak_pairs_formal/`, `awgn/celeba_formal/` and CelebA entries in `awgn/standalone_baselines_formal/` |
| Where is consistency applied and which noise is shared? | `awgn/consistency_location/`, `awgn/noise_coupling/`, `synthetic/` |
| How does performance change at lower SNR? | Re-evaluate the 8 dB Waterbirds checkpoints at −6 and −2 dB |
| Which costs arise from running both views? | `cost/` and `scripts/benchmark_training.py` |
| Which auxiliary studies are available? | `lowlabel/`, `rayleigh/`, `awgn/colored_mnist_study_formal/`, `awgn/vife_waterbirds_formal/` and the remaining objective variants |

For the Waterbirds comparison with recent methods, keep task-only and CSD-only in the `recent_baselines_formal` family. Other families can have methods with similar names and different loss settings. In particular, the core `waterbirds/csd` recipe includes group reweighting.

## SyntheticShapes

This example uses the 8 dB recipe with consistency and no edited CE. The synthetic generator uses independent training noise and shares channel noise for paired evaluation. It needs no external data. Unlike the quick software test, this command uses the full training schedule.

```bash
python prepare.py --example --output local_runs/shapes
python train.py --config local_runs/shapes/config.json
for DRAW in 42001 42002 42003 42004 42005
do
  python evaluate.py --checkpoint local_runs/shapes/run/best.pt --split test --snr-db 8 --channel-noise-seed "$DRAW" --out "local_runs/shapes/test_$DRAW.json"
done
python scripts/summarize.py local_runs/shapes
```

The example expands `synthetic/shapes_matched_u_cfc1_awgn_seed42_snr8`. Use `cfc0` for the corresponding control. Use `snrm2` or `snrm6` and the matching evaluation SNR for the other two training conditions. The `matched_l` entries add supervision on edited images. For a multi-seed comparison, prepare each seed in a distinct directory.

## From a checkpoint to a paired comparison

For a custom run, set `DATA` to the data root, `RECIPE` to a catalog key and `RUN` to a fresh directory. Most training recipes use the following sequence. Oxford evaluation, classifiers with an extra fitting stage, and GPU timing are described below.

```bash
DATA=/path/to/datasets
RECIPE=awgn/recent_baselines_formal/waterbirds_recent_baselines_formal_csd_only_seed42_snr8
RUN=local_runs/no_group_csd_42
python prepare.py --experiment "$RECIPE" --datasets "$DATA" --output "$RUN"
python train.py --config "$RUN/config.json"
for DRAW in 42001 42002 42003 42004 42005
do
  python evaluate.py --checkpoint "$RUN/run/best.pt" --split test --snr-db 8 --channel-noise-seed "$DRAW" --out "$RUN/test_$DRAW.json"
done
python scripts/summarize.py "$RUN"
```

Use the same steps for the other five seeds and for the control template `awgn/no_group_control_formal/waterbirds_no_group_control_formal_matched_exposure_no_group_seed42_snr8` with `--seed`. For the CSD arm, choose each seed's own catalog identifier. With directories named as below, run

```bash
python scripts/summarize.py local_runs/no_group_csd_4[2-7] > local_runs/csd.json
python scripts/summarize.py local_runs/no_group_control_4[2-7] > local_runs/control.json
python scripts/analyze.py compare --protocol no_group local_runs/csd.json local_runs/control.json
```

The inputs to `compare` are single-method reports from `summarize.py`, in treatment then control order. For runs made with the plan workflow, supply each `seedNN` directory to `summarize.py` to read its `evaluation/draw_*.json` files. Use the plan's own `aggregate` command for full artifact checks. Single-method reports express seed means in percent. Paired reports express differences in percentage points. Fewer flips are favorable. All other reported metrics favor larger values. The bootstrap resamples training seeds after draw averaging, using 100,000 replicates. Run `python scripts/analyze.py compare --help` to see available resampling protocols. Select the one matching the actual contrast.

### Pair validity

For each of `q000`, `q010`, `q025` and `q050` use that level's own `csd` and `matched_exposure_control` recipes under `awgn/pair_contamination_formal/`. The assignment for seed 42 is included. Other seeds use local Waterbirds metadata to rebuild assignments. Compare each matched pair of summaries with `--protocol contamination` and save the JSON as `q000.json`, `q010.json`, `q025.json` and `q050.json`. Then run

```bash
python scripts/analyze.py slopes q000.json q010.json q025.json q050.json
```

The slope comes from fitting a line with an intercept to the four differences within each seed. For channel stress, keep the training checkpoint fixed, change the evaluation SNR and save each SNR's five draws in its own directory. For the independent-noise ablation, use the CSD-only model in the recent-baseline family as the shared-noise comparator.

### Oxford evaluation and partial labels

The core plan prepares the test override automatically. For individual full-label runs, prepare `evaluation/oxford_full` once and supply its `config.json` to every test call with `--data-config`. For the partial-label study, use `evaluation/oxford_lowlabel`.

```bash
python prepare.py --experiment lowlabel/oxford_label25_csd_seed42 --datasets "$DATA" --output local_runs/partial
python train.py --config local_runs/partial/config.json
python prepare.py --experiment evaluation/oxford_lowlabel --datasets "$DATA" --output local_runs/partial_eval
python evaluate.py --checkpoint local_runs/partial/run/best.pt --data-config local_runs/partial_eval/config.json --split test --snr-db 8 --channel-noise-seed 42001 --out local_runs/partial/test_42001.json
```

Repeat all five draws. The partial-label recipes retain 735 training labels. Choose the pseudo-label threshold by validation score within each seed, breaking ties in the order 0.95, 0.5, 0. The assignment can also be regenerated with `scripts/make_lowlabel_manifest.py`. Keep its hash inputs unchanged.

## Baselines with extra stages

- **AFR** uses a prepared `awgn/standalone_baselines_afr_formal/` recipe. Run `python scripts/run_afr.py --config local_runs/afr/config.json` with the prepared path. The adapter runs both training stages and requires two fresh output directories.
- **MAT and XRM** use `--artifact-root` during preparation. Read the prepared loss settings for `mat_heldout_logits_path` or `group_style_artifact_path`. Before training, use `python scripts/build_xrm.py --config "$RUN/config.json" --xrm-seed 42 --lrs 0.001 --out-dir "$XRM_DIR"`, where `XRM_DIR` is the specified artifact's parent directory. Use a matching seed for each run and `--expected-dataset celeba_wilds` for CelebA.
- **EvA-E** uses a task-only checkpoint. Supply `--method eva_e --checkpoint PATH --out-dir DIR --posthoc-seed 42` to `scripts/run_posthoc.py`. Waterbirds uses paired validation data to select the erasure rate. For the CelebA setting, also pass `--factual-only-cache --selection-cf-csd-weight 0 --erase-ratios 0.11 --draw-seeds 41001 41002 41003 41004 41005`. Use the external test draws 42001–42005 on the resulting `best.pt`.
- **DFR** uses `scripts/run_dfr.py` to fit a head on a separate split. Use its `dfr.pt` checkpoint for external evaluation.

These are adaptations to the communication model. See each adapter's `--help` for its inputs.

## Training cost

Use an otherwise idle NVIDIA GPU with `nvidia-smi` power sampling. Run from the repository root with `DATA` set as above.

```bash
python - "$DATA" <<'PY'
import json, sys
from pathlib import Path
from prepare import CATALOG, prepare
base = Path("local_runs/timing")
base.mkdir(parents=True, exist_ok=False)
items = []
for key in sorted(json.loads(CATALOG.read_text(encoding="utf-8"))):
    if key.startswith("cost/"):
        method = key.split("/")[1]
        for repeat in (1, 2, 3):
            config = prepare(key, sys.argv[1], base / f"{method}_{repeat}", repeat=repeat)
            items.append(dict(method=method, repeat=repeat, config=str(config)))
(base / "manifest.json").write_text(json.dumps(dict(inventory=items), indent=2), encoding="utf-8")
PY
python scripts/benchmark_training.py --manifest local_runs/timing/manifest.json --out-dir local_runs/timing_measurements --gpu-index 0
python scripts/analyze.py cost local_runs/timing_measurements/cost_records.json
```

The benchmark samples 500 steps after 50 warmup steps in epoch one. Both paired arms have zero pair-loss weight during this window. The cost ratios describe this training stage. They do not estimate the incremental cost of a nonzero pair loss later in training. Energy covers GPU power only.
