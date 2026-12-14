# CSD-SemCom

Official implementation of **Coupled Semantic Distortion for Robust Task-Oriented Communication under Nuisance Shifts** (AAAI 2027, Main Technical Track).

[Method](docs/TECHNICAL_NOTES.md) · [Experiments](docs/EXPERIMENTS.md) · [License status](docs/LICENSE_STATUS.md)

## Quick start

Run the CPU smoke test from the repository root in a fresh Python 3.10 environment. It uses synthetic data and requires no pretrained weights.

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python scripts/smoke_test.py
```

## Main experiments

For GPU training, use CUDA-compatible builds of PyTorch and torchvision. Follow the [dataset setup guide](docs/DATASETS.md) and replace `/path/to/datasets` with your data directory.

```bash
python scripts/reproduce.py prepare --dataset waterbirds --datasets /path/to/datasets --output local_runs/waterbirds
python scripts/reproduce.py train --plan local_runs/waterbirds/plan.json
python scripts/reproduce.py evaluate --plan local_runs/waterbirds/plan.json
python scripts/reproduce.py aggregate --plan local_runs/waterbirds/plan.json --output local_runs/waterbirds_summary
```

For Oxford-Pets–DTD Breed37, replace `waterbirds` with `oxford` in all four commands. See the [reproduction guide](docs/REPRODUCE.md) for settings, baselines and evaluation details.
