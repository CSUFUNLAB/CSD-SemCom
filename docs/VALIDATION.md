# Validation

Run from the repository root in an environment with the [required packages](../requirements.txt).

```bash
python -m unittest discover -s tests -v
python scripts/smoke_test.py
```

The CPU checks used Python 3.10.20, PyTorch 2.5.1, torchvision 0.20.1, NumPy 2.2.6, SciPy 1.15.3 and Pillow 12.2.0. The tests cover paired execution, loss gradients and schedules, validation-based selection, evaluation overrides, data assignments, incomplete draws, summary units and statistical comparisons.

The quick check trains on generated shapes and runs five evaluations of the selected checkpoint. A separate integration check used small generated images in Waterbirds format, a randomly initialized backbone, one epoch per method and ten external evaluations across both arms. These checks exercise the software. They provide no evidence about benchmark accuracy.

All catalog entries were materialized with local placeholder data paths. Both main plans were checked for matched data, channel, model, optimizer and training policies. The extended analysis utilities were checked against paired seed records, invalid-pair trends and timing measurements. A full training sweep, third-party data download and a new GPU energy benchmark were outside these checks.

For full runs, preserve the prepared configurations, metadata, checkpoints, evaluation JSON files and checksum sidecars locally. The plan aggregator checks the validation-selected checkpoint, completed epoch budget, expected training seeds and channel draws. It reports collapse diagnostics and rejects incomplete or mixed inputs. Use a new directory for a new run.
