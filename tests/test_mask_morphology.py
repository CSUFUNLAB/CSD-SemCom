from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from coupled_semantic_distortion.data.factory import build_datasets
from coupled_semantic_distortion.data.waterbirds import WaterbirdsConfig, WaterbirdsDataset


class MaskRobustnessMaskMorphologyTest(unittest.TestCase):
    @staticmethod
    def _fixture(root: Path) -> tuple[Path, Path]:
        dataset = root / "waterbirds"
        masks = root / "segmentations"
        for base in (dataset, masks):
            (base / "001.Bird").mkdir(parents=True)
        rows = []
        for index, (label, style, split) in enumerate(
            ((0, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 2), (0, 1, 1), (0, 0, 2))
        ):
            relative = f"001.Bird/image_{index}.jpg"
            Image.new("RGB", (21, 21), (40 + index, 80, 120)).save(dataset / relative)
            mask = Image.new("L", (21, 21), 0)
            for x in range(6, 15):
                for y in range(6, 15):
                    mask.putpixel((x, y), 200)
            mask.save(masks / Path(relative).with_suffix(".png"))
            rows.append(
                {
                    "img_filename": relative,
                    "y": label,
                    "place": style,
                    "split": split,
                }
            )
        with (dataset / "metadata.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=("img_filename", "y", "place", "split"))
            writer.writeheader()
            writer.writerows(rows)
        return dataset, masks

    def test_no_same_place_fallback_for_incomplete_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset, masks = self._fixture(Path(tmp))
            metadata = dataset / "metadata.csv"
            lines = metadata.read_text().splitlines()
            metadata.write_text("\n".join(lines[:-1]) + "\n")
            with self.assertRaisesRegex(ValueError, "opposite-place donor"):
                WaterbirdsDataset(
                    WaterbirdsConfig(
                        split="test",
                        root=str(dataset),
                        segmentation_root=str(masks),
                        counterfactual_mode="same_instance_background",
                    )
                )

    def test_none_path_is_exact_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset, masks = self._fixture(Path(tmp))
            ds = WaterbirdsDataset(
                WaterbirdsConfig(
                    split="train",
                    root=str(dataset),
                    segmentation_root=str(masks),
                    counterfactual_mode="same_instance_background",
                    mask_blur_radius=0,
                )
            )
            raw = Image.open(masks / "001.Bird/image_0.png").convert("L")
            actual = ds._load_mask(dataset / "001.Bird/image_0.jpg", raw.size)
            self.assertEqual(actual.tobytes(), raw.tobytes())
            self.assertEqual(ds._mask_morphology_radius(raw.size), 0)

    def test_erode_and_dilate_are_ordered_and_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset, masks = self._fixture(Path(tmp))
            image_path = dataset / "001.Bird/image_0.jpg"
            outputs = {}
            for mode in ("erode", "dilate"):
                ds = WaterbirdsDataset(
                    WaterbirdsConfig(
                        split="train",
                        root=str(dataset),
                        segmentation_root=str(masks),
                        counterfactual_mode="same_instance_background",
                        mask_blur_radius=0,
                        mask_morphology=mode,
                        mask_morphology_fraction=0.1,
                    )
                )
                first = ds._load_mask(image_path, (21, 21))
                second = ds._load_mask(image_path, (21, 21))
                self.assertEqual(first.tobytes(), second.tobytes())
                self.assertEqual(ds._mask_morphology_radius(first.size), 2)
                outputs[mode] = np.asarray(first, dtype=np.int16)
            nominal = np.asarray(
                Image.open(masks / "001.Bird/image_0.png").convert("L"),
                dtype=np.int16,
            )
            self.assertTrue(np.all(outputs["erode"] <= nominal))
            self.assertTrue(np.all(outputs["dilate"] >= nominal))
            self.assertLess(outputs["erode"].sum(), nominal.sum())
            self.assertGreater(outputs["dilate"].sum(), nominal.sum())

    def test_factory_applies_morphology_to_train_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset, masks = self._fixture(Path(tmp))
            config = {
                "seed": 42,
                "data": {
                    "name": "waterbirds",
                    "root": str(dataset),
                    "segmentation_root": str(masks),
                    "counterfactual_mode": "same_instance_background",
                    "mask_blur_radius": 0,
                    "train_mask_morphology": "erode",
                    "train_mask_morphology_fraction": 0.1,
                    "val_mask_morphology": "none",
                    "val_mask_morphology_fraction": 0.0,
                    "test_mask_morphology": "none",
                    "test_mask_morphology_fraction": 0.0,
                },
            }
            datasets = build_datasets(config)
            self.assertEqual(datasets["train"].cfg.mask_morphology, "erode")
            self.assertEqual(datasets["train"].cfg.mask_morphology_fraction, 0.1)
            self.assertEqual(datasets["val"].cfg.mask_morphology, "none")
            self.assertEqual(datasets["test"].cfg.mask_morphology, "none")

    def test_invalid_morphology_combinations_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset, masks = self._fixture(Path(tmp))
            common = {
                "split": "train",
                "root": str(dataset),
                "segmentation_root": str(masks),
                "counterfactual_mode": "same_instance_background",
            }
            with self.assertRaises(ValueError):
                WaterbirdsDataset(
                    WaterbirdsConfig(
                        **common,
                        mask_morphology="none",
                        mask_morphology_fraction=0.01,
                    )
                )
            with self.assertRaises(ValueError):
                WaterbirdsDataset(
                    WaterbirdsConfig(
                        **common,
                        mask_morphology="erode",
                        mask_morphology_fraction=0.0,
                    )
                )


if __name__ == "__main__":
    unittest.main()
