import unittest
import csv
import hashlib
import json
import tempfile
from pathlib import Path
from unittest import mock

import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from PIL import Image

from coupled_semantic_distortion.data.colored_mnist import ColoredMNISTConfig, ColoredMNISTDataset
from coupled_semantic_distortion.data.factory import build_datasets
from coupled_semantic_distortion.data.overrides import apply_data_override
from coupled_semantic_distortion.data.oxford_pets_dtd import (
    OxfordPetsDTDConfig,
    OxfordPetsDTDDataset,
)
from coupled_semantic_distortion.data.waterbirds import WaterbirdsConfig, WaterbirdsDataset
from coupled_semantic_distortion.engine.trainer import Trainer
from coupled_semantic_distortion.losses.csd import counterfactual_csd_loss
from coupled_semantic_distortion.losses.irm import (
    irmv1_scale_penalty,
    receiver_classifier_gradient_penalty,
    resolve_environment_ids,
)
from coupled_semantic_distortion.models.task_heads import TaskHead
from scripts.benchmark_training import integrate_power_samples
from scripts.build_pet_pairs import (
    _filter_invalid_trimaps,
    _index_pet_images,
)
from scripts.build_breed_pairs import (
    DTD37_CLASSES,
    assign_alignment,
    nonaligned_style,
)


class TestRobustnessExtensionsIRMVIFE(unittest.TestCase):
    def test_irmv1_matches_explicit_per_environment_scale_gradients(self):
        logits = torch.tensor(
            [[1.2, -0.4], [0.3, 0.8], [-0.2, 1.1], [0.7, -0.1]],
            requires_grad=True,
        )
        targets = torch.tensor([0, 1, 1, 0])
        environments = torch.tensor([0, 0, 1, 1])
        actual = irmv1_scale_penalty(logits, targets, environments)

        scale = torch.ones((), requires_grad=True)
        expected_parts = []
        for env_id in (0, 1):
            mask = environments == env_id
            risk = F.cross_entropy(logits[mask] * scale, targets[mask])
            expected_parts.append(torch.autograd.grad(risk, scale, create_graph=True)[0].square())
        expected = torch.stack(expected_parts).mean()
        self.assertTrue(torch.allclose(actual, expected))

        actual.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_vife_receiver_penalty_supports_second_order_backward(self):
        torch.manual_seed(4)
        feature_net = nn.Linear(5, 3)
        task_head = TaskHead(3, 2, hidden_dim=4)
        x = torch.randn(8, 5)
        targets = torch.tensor([0, 1, 0, 1, 1, 0, 1, 0])
        environments = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
        logits = task_head(feature_net(x))

        penalty = receiver_classifier_gradient_penalty(
            logits,
            targets,
            environments,
            task_head.parameters(),
        )
        self.assertGreaterEqual(float(penalty.detach()), 0.0)
        (F.cross_entropy(logits, targets) + 0.1 * penalty).backward()
        self.assertIsNotNone(feature_net.weight.grad)
        self.assertTrue(torch.isfinite(feature_net.weight.grad).all())
        for parameter in task_head.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_environment_resource_modes_are_explicit(self):
        y = torch.tensor([0, 0, 1, 1])
        style = torch.tensor([0, 1, 0, 1])
        batch_env = torch.tensor([0, 1, 0, 1])
        self.assertTrue(
            torch.equal(
                resolve_environment_ids(
                    mode="batch_env",
                    y=y,
                    style=style,
                    batch_environment=batch_env,
                    num_styles=2,
                ),
                batch_env,
            )
        )
        self.assertTrue(
            torch.equal(
                resolve_environment_ids(
                    mode="style",
                    y=y,
                    style=style,
                    batch_environment=batch_env,
                    num_styles=2,
                ),
                style,
            )
        )
        self.assertTrue(
            torch.equal(
                resolve_environment_ids(
                    mode="group",
                    y=y,
                    style=style,
                    batch_environment=batch_env,
                    num_styles=2,
                ),
                torch.tensor([0, 1, 2, 3]),
            )
        )
        with self.assertRaises(KeyError):
            resolve_environment_ids(
                mode="batch_env",
                y=y,
                style=style,
                batch_environment=None,
                num_styles=2,
            )

    def test_rex_style_environment_does_not_fold_in_task_label(self):
        per_sample = torch.tensor([1.0, 3.0, 5.0, 7.0])
        style = torch.tensor([0, 0, 1, 1])
        actual = Trainer._environment_risk_variance(per_sample, style)
        # Environment means are 2 and 6, whose population variance is 4.
        self.assertEqual(float(actual), 4.0)

    def test_native_manifest_override_can_unlock_only_test_manifest(self):
        checkpoint = {
            "data": {
                "name": "oxford_pets_dtd",
                "train_manifest": "train.json",
                "val_manifest": "val.json",
                "num_classes": 2,
                "num_styles": 2,
            }
        }
        effective, metadata = apply_data_override(
            checkpoint,
            {"data": {"test_manifest": "frozen_test.json", "num_classes": 2}},
            mode="native_support",
        )
        self.assertEqual(effective["data"]["test_manifest"], "frozen_test.json")
        self.assertEqual(effective["data"]["train_manifest"], "train.json")
        self.assertEqual(metadata["overridden_keys"], ["test_manifest"])

    def test_colored_mnist_two_source_domains_are_fixed_equal_partitions(self):
        dataset = object.__new__(ColoredMNISTDataset)
        dataset.cfg = ColoredMNISTConfig(split="train")
        dataset.indices = list(range(10))
        dataset.spurious_probs = (0.9, 0.8)
        self.assertEqual([dataset._environment_id(i) for i in range(10)], [0] * 5 + [1] * 5)

        dataset.cfg = ColoredMNISTConfig(split="val")
        dataset.spurious_probs = (0.5,)
        self.assertEqual([dataset._environment_id(i) for i in range(10)], [0] * 10)

    def test_oxford_manifest_filter_excludes_empty_foreground_before_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_root = root / "mirror" / "train" / "class"
            annotations = root / "official_annotations"
            trimaps = annotations / "trimaps"
            image_root.mkdir(parents=True)
            trimaps.mkdir(parents=True)
            records = []
            for source_id in ("valid_pet_1", "empty_pet_1"):
                Image.new("RGB", (10, 10), (120, 40, 10)).save(image_root / f"{source_id}.jpg")
                records.append({"source_id": source_id, "category": 0, "y": 0, "species": 0})
            valid = np.full((10, 10), 2, dtype=np.uint8)
            valid[:5] = 1
            Image.fromarray(valid, mode="L").save(trimaps / "valid_pet_1.png")
            Image.fromarray(np.full((10, 10), 2, dtype=np.uint8), mode="L").save(
                trimaps / "empty_pet_1.png"
            )

            lookup = _index_pet_images(root / "mirror")
            kept, excluded = _filter_invalid_trimaps(
                records,
                image_lookup=lookup,
                annotations=annotations,
                source_split="trainval",
            )
            self.assertEqual([record["source_id"] for record in kept], ["valid_pet_1"])
            self.assertEqual(kept[0]["hard_foreground_fraction"], 0.5)
            self.assertEqual([record["source_id"] for record in excluded], ["empty_pet_1"])
            self.assertEqual(excluded[0]["reason"], "hard_foreground_fraction_below_threshold")

    def test_oxford_breed37_texture_mapping_is_complete_and_deterministic(self):
        self.assertEqual(len(DTD37_CLASSES), 37)
        self.assertEqual(len(set(DTD37_CLASSES)), 37)
        self.assertEqual(tuple(sorted(DTD37_CLASSES)), DTD37_CLASSES)
        for split in ("train", "val", "test"):
            for breed in range(37):
                first = nonaligned_style(breed, split, f"pet_{breed}_17")
                second = nonaligned_style(breed, split, f"pet_{breed}_17")
                self.assertEqual(first, second)
                self.assertIn(first, range(37))
                self.assertNotEqual(first, breed)

    def test_oxford_breed37_alignment_is_stratified_per_breed(self):
        records = [
            {"source_id": f"breed_{breed}_{idx}", "category": breed}
            for breed in range(37)
            for idx in range(20)
        ]
        train = assign_alignment(records, "train")
        validation = assign_alignment(records, "val")
        self.assertEqual(train, assign_alignment(records, "train"))
        for breed in range(37):
            ids = [f"breed_{breed}_{idx}" for idx in range(20)]
            self.assertEqual(sum(train[source_id] for source_id in ids), 19)
            self.assertEqual(sum(validation[source_id] for source_id in ids), 10)

    def test_power_integration_clips_to_measurement_window(self):
        samples = [(0.0, 100.0), (1.0, 200.0), (2.0, 100.0), (3.0, 100.0)]
        # [0.5, 1.0] linearly interpolates 150 -> 200 W (87.5 J), then
        # [1.0, 2.0] integrates 200 -> 100 W (150 J).
        self.assertAlmostEqual(integrate_power_samples(samples, 0.5, 2.0), 237.5)

    def test_csd_none_reduction_preserves_legacy_batch_mean(self):
        torch.manual_seed(9)
        logits = torch.randn(6, 3)
        logits_cf = torch.randn(6, 3)
        per_sample = counterfactual_csd_loss(logits, logits_cf, reduction="none")
        self.assertEqual(tuple(per_sample.shape), (6,))
        self.assertTrue(
            torch.allclose(per_sample.mean(), counterfactual_csd_loss(logits, logits_cf))
        )

    def test_waterbirds_contamination_is_exact_deterministic_and_label_changing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "waterbirds"
            masks = Path(tmp) / "masks"
            root.mkdir()
            masks.mkdir()
            rows = []
            for idx in range(8):
                label = (idx // 2) % 2
                style = idx % 2
                name = f"image_{idx}.jpg"
                Image.new("RGB", (12, 12), (20 + idx * 20, 30, 40)).save(root / name)
                Image.new("L", (12, 12), 255).save(masks / f"image_{idx}.png")
                rows.append({"img_filename": name, "y": label, "place": style, "split": 0})
            with (root / "metadata.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=("img_filename", "y", "place", "split"))
                writer.writeheader()
                writer.writerows(rows)

            config = WaterbirdsConfig(
                split="train",
                root=str(root),
                segmentation_root=str(masks),
                counterfactual_mode="same_instance_background",
                counterfactual_invalid_fraction=0.5,
                counterfactual_invalid_seed=17,
                pair_weight_mode="oracle_validity",
                image_size=12,
                train_augment=False,
                mask_blur_radius=0,
            )
            first = WaterbirdsDataset(config)
            second = WaterbirdsDataset(config)
            self.assertEqual(first.pair_validity, second.pair_validity)
            self.assertEqual(sum(not valid for valid in first.pair_validity), 4)
            for idx, valid in enumerate(first.pair_validity):
                item = first[idx]
                self.assertEqual(bool(item["cf_pair_valid"]), valid)
                self.assertEqual(float(item["pair_weight"]), 1.0 if valid else 0.0)
                if not valid:
                    self.assertNotEqual(int(item["cf_y"]), int(item["y"]))
                    self.assertFalse(bool(item["cf_is_same_instance"]))

            records = []
            for idx, source in enumerate(first.rows):
                pair = first.rows[first.pair_indices[idx]]
                valid = bool(first.pair_validity[idx])
                records.append(
                    {
                        "source": source["path"].relative_to(first.root).as_posix(),
                        "pair": pair["path"].relative_to(first.root).as_posix(),
                        "valid": valid,
                        "y": int(source["y"]),
                        "style": int(source["style"]),
                        "cf_y": int(source["y"] if valid else pair["y"]),
                        "style_cf": int(pair["style"]),
                    }
                )
            assignment = {
                "artifact_type": "robustness_extensions_waterbirds_contamination_assignment_v1",
                "split": "train",
                "invalid_fraction": 0.5,
                "invalid_seed": 17,
                "records": records,
            }
            assignment["manifest_canonical_sha256"] = hashlib.sha256(
                json.dumps(assignment, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            assignment_path = Path(tmp) / "assignment.json"
            assignment_path.write_text(json.dumps(assignment), encoding="utf-8")
            verified_config = WaterbirdsConfig(
                **{
                    **config.__dict__,
                    "counterfactual_assignment_manifest": str(assignment_path),
                }
            )
            verified = WaterbirdsDataset(verified_config)
            self.assertEqual(verified.pair_indices, first.pair_indices)
            assignment["records"][0]["valid"] = not assignment["records"][0]["valid"]
            assignment_path.write_text(json.dumps(assignment), encoding="utf-8")
            with self.assertRaises(ValueError):
                WaterbirdsDataset(verified_config)

    def test_validation_only_development_does_not_construct_test_dataset(self):
        config = {
            "seed": 42,
            "data": {
                "name": "colored_mnist",
                "root": "/unused",
                "train_spurious_probs": [0.9, 0.8],
                "val_spurious_prob": 0.5,
                "test_spurious_prob": 0.1,
                "download": False,
            },
        }
        with mock.patch(
            "coupled_semantic_distortion.data.factory.ColoredMNISTDataset",
            side_effect=lambda dataset_config: dataset_config,
        ) as constructor:
            datasets = build_datasets(config, requested_splits=("train", "val"))
        self.assertEqual(set(datasets), {"train", "val"})
        self.assertEqual(
            [call.args[0].split for call in constructor.call_args_list], ["train", "val"]
        )

    def test_oxford_pets_dtd_pair_keeps_hard_foreground_and_changes_background(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pet_path = root / "pet.jpg"
            trimap_path = root / "trimap.png"
            bg_path = root / "striped.jpg"
            bg_cf_path = root / "dotted.jpg"
            Image.new("RGB", (12, 12), (240, 20, 20)).save(pet_path)
            trimap = Image.new("L", (12, 12), 2)
            for x_coord in range(3, 9):
                for y_coord in range(3, 9):
                    trimap.putpixel((x_coord, y_coord), 1)
            trimap.save(trimap_path)
            Image.new("RGB", (12, 12), (10, 220, 10)).save(bg_path)
            Image.new("RGB", (12, 12), (10, 10, 220)).save(bg_cf_path)
            manifest_path = root / "train_manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "artifact_type": "oxford_pets_dtd_pair_manifest_v1",
                        "split": "train",
                        "records": [
                            {
                                "source_id": "pet_1",
                                "pet_image": str(pet_path),
                                "trimap": str(trimap_path),
                                "background": str(bg_path),
                                "background_cf": str(bg_cf_path),
                                "y": 0,
                                "style": 0,
                                "style_cf": 1,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            dataset = OxfordPetsDTDDataset(
                OxfordPetsDTDConfig(
                    split="train",
                    manifest_path=str(manifest_path),
                    image_size=12,
                    imagenet_normalize=False,
                    train_augment=False,
                )
            )
            factual, counterfactual, alpha = dataset.compose_pair(0)
            factual_array = torch.from_numpy(np.array(factual).copy())
            cf_array = torch.from_numpy(np.array(counterfactual).copy())
            alpha_array = torch.from_numpy(np.array(alpha).copy())
            hard_foreground = alpha_array == 255
            background = alpha_array == 0
            self.assertTrue(torch.equal(factual_array[hard_foreground], cf_array[hard_foreground]))
            self.assertTrue(torch.any(factual_array[background] != cf_array[background]))
            item = dataset[0]
            self.assertEqual(tuple(item["x"].shape), (3, 12, 12))
            self.assertTrue(bool(item["cf_pair_valid"]))

    def test_oxford_pets_dtd_loader_accepts_breed37_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pet_path = root / "pet.jpg"
            trimap_path = root / "trimap.png"
            bg_path = root / "aligned.jpg"
            bg_cf_path = root / "misaligned.jpg"
            Image.new("RGB", (10, 10), (220, 30, 30)).save(pet_path)
            trimap = np.full((10, 10), 2, dtype=np.uint8)
            trimap[2:8, 2:8] = 1
            Image.fromarray(trimap, mode="L").save(trimap_path)
            Image.new("RGB", (10, 10), (20, 180, 20)).save(bg_path)
            Image.new("RGB", (10, 10), (20, 20, 180)).save(bg_cf_path)
            manifest_path = root / "train.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "artifact_type": "oxford_pets_dtd_pair_manifest_v1",
                        "benchmark_variant": "breed37_v2",
                        "split": "train",
                        "num_classes": 37,
                        "records": [
                            {
                                "source_id": "pet_37",
                                "pet_image": str(pet_path),
                                "trimap": str(trimap_path),
                                "background": str(bg_path),
                                "background_cf": str(bg_cf_path),
                                "y": 36,
                                "style": 1,
                                "style_cf": 0,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            item = OxfordPetsDTDDataset(
                OxfordPetsDTDConfig(
                    split="train",
                    manifest_path=str(manifest_path),
                    image_size=10,
                    imagenet_normalize=False,
                    train_augment=False,
                )
            )[0]
            self.assertEqual(int(item["y"]), 36)
            self.assertEqual(int(item["style"]), 1)
            self.assertEqual(int(item["style_cf"]), 0)
            self.assertEqual(int(item["env"]), 1)


if __name__ == "__main__":
    unittest.main()
