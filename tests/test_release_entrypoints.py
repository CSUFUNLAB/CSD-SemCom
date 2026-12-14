"""Regression checks for portable entry points, quarantine and provenance guards."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from coupled_semantic_distortion.channels.factory import apply_snr_override, build_channel
from coupled_semantic_distortion.data.factory import build_datasets, build_loaders
from coupled_semantic_distortion.data.overrides import apply_data_override
from coupled_semantic_distortion.engine.trainer import Trainer


class ReleaseEntrypointTests(unittest.TestCase):
    def test_snr_override_works_when_config_uses_default(self):
        for name in ("awgn", "rayleigh"):
            config = {"channel": {"name": name}}
            apply_snr_override(config, -6.0)
            self.assertEqual(build_channel(config).snr_db, -6.0)
        config = {}
        apply_snr_override(config, -2.0)
        self.assertEqual(build_channel(config).snr_db, -2.0)

    def test_snr_override_rejects_unsupported_or_nonfinite(self):
        with self.assertRaises(ValueError):
            apply_snr_override({"channel": {"name": "packet_loss"}}, 8.0)
        for value in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                apply_snr_override({}, value)

    def test_afr_subset_is_not_read_for_validation_or_test(self):
        config = {"data": {"train_subset_manifest_path": "nonexistent-train-only.json"}}
        for split in ("val", "test"):
            with patch(
                "coupled_semantic_distortion.data.factory.build_datasets",
                return_value={split: torch.arange(4)},
            ):
                loaders = build_loaders(config, requested_splits=(split,))
                self.assertEqual(list(loaders), [split])
                self.assertEqual(len(loaders[split].dataset), 4)

    def test_afr_subset_still_applies_to_training(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "split.json"
            path.write_text(
                json.dumps(
                    dict(
                        artifact_type="standalone_baselines_afr_train_split_v1",
                        split="train",
                        test_accessed=False,
                        train_group_labels_used=False,
                        total_examples=4,
                        indices=[1, 3],
                    )
                ),
                encoding="utf-8",
            )
            config = {"data": {"train_subset_manifest_path": str(path)}}
            with patch(
                "coupled_semantic_distortion.data.factory.build_datasets",
                return_value={"train": torch.arange(4)},
            ):
                loader = build_loaders(config, requested_splits=("train",))["train"]
                self.assertEqual(loader.dataset.indices, [1, 3])

    def test_native_override_replaces_or_clears_old_manifest_digest(self):
        config = {"data": {"test_manifest": "old.json", "test_manifest_sha256": "old"}}
        updated, meta = apply_data_override(config, {"test_manifest": "new.json"})
        self.assertNotIn("test_manifest_sha256", updated["data"])
        self.assertIn("test_manifest_sha256", meta["cleared_checkpoint_keys"])
        updated, _ = apply_data_override(
            config, {"test_manifest": "new.json", "test_manifest_sha256": "new"}
        )
        self.assertEqual(updated["data"]["test_manifest_sha256"], "new")

    def test_manifest_digest_checked_before_dataset_io(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            path.write_text("{}", encoding="utf-8")
            config = {
                "data": {
                    "name": "oxford_pets_dtd",
                    "test_manifest": str(path),
                    "test_manifest_sha256": "0" * 64,
                    "train_manifest": "quarantined-missing.json",
                    "train_manifest_sha256": "0" * 64,
                }
            }
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                build_datasets(config, requested_splits=("test",))
            config["data"]["test_manifest_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            with patch("coupled_semantic_distortion.data.factory.OxfordPetsDTDDataset") as dataset:
                build_datasets(config, requested_splits=("test",))
                dataset.assert_called_once()

    def test_checkpoint_selection_rejects_training_or_test_fields(self):
        for metric in ("train_acc", "test_acc", "epoch"):
            with self.assertRaisesRegex(ValueError, "validation metric"):
                Trainer({"train": {"save_best_metric": metric}})

    def test_checkpoint_selection_rejects_nonfinite_values(self):
        trainer = Trainer.__new__(Trainer)
        trainer.config = {"train": {"save_best_metric": "val_acc"}}
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaisesRegex(ValueError, "finite"):
                trainer._selection_metric({"val_acc": value})
        self.assertEqual(trainer._selection_metric({"val_acc": 0.5}), 0.5)

    def test_training_refuses_to_overwrite_existing_run(self):
        with tempfile.TemporaryDirectory() as temp:
            sentinel = Path(temp) / "best.pt"
            sentinel.write_bytes(b"preserve existing checkpoint")
            with self.assertRaisesRegex(FileExistsError, "nonempty run directory"):
                Trainer({"train": {"save_best_metric": "val_acc"}, "output_dir": temp})
            self.assertEqual(sentinel.read_bytes(), b"preserve existing checkpoint")


if __name__ == "__main__":
    unittest.main()
