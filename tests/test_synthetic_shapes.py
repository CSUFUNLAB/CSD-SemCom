import unittest
import json
import copy
from pathlib import Path

import torch

from coupled_semantic_distortion.data.factory import build_datasets
from coupled_semantic_distortion.utils.config import load_json_config


ROOT = Path(__file__).resolve().parents[1]


class SyntheticShapesProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        catalog = json.loads((ROOT / "configs/experiments.json").read_text())
        cls.full_config = next(
            c
            for k, c in catalog.items()
            if k.startswith("synthetic/") and "cfc1_awgn_seed42_snr8" in k
        )
        cls.full_datasets = build_datasets(cls.full_config)

    def test_test_groups_are_unseen_and_use_reserved_shifts(self):
        train = self.full_datasets["train"]
        test = self.full_datasets["test"]
        train_groups = set()
        train_shifts = set()
        for idx in range(len(train)):
            item = train[idx]
            y = int(item["y"].item())
            style = int(item["style"].item())
            train_groups.add((y, style))
            train_shifts.add((style - y) % 4)

        self.assertEqual(train_shifts, {0, 1})
        for idx in range(len(test)):
            item = test[idx]
            y = int(item["y"].item())
            style = int(item["style"].item())
            style_cf = int(item["style_cf"].item())
            self.assertEqual((style - y) % 4, 2)
            self.assertEqual((style_cf - y) % 4, 3)
            self.assertNotIn((y, style), train_groups)

    def test_paired_noise_makes_content_only_counterfactual_identical(self):
        config = copy.deepcopy(self.full_config)
        config["data"]["render_mode"] = "content_only"
        datasets = build_datasets(config)
        for split in ["train", "val", "test"]:
            for idx in [0, 1, 17, 101]:
                item = datasets[split][idx]
                self.assertTrue(torch.equal(item["x"], item["x_cf"]))

    def test_full_counterfactual_changes_style_render(self):
        test = self.full_datasets["test"]
        for idx in [0, 1, 17, 101]:
            item = test[idx]
            self.assertFalse(torch.equal(item["x"], item["x_cf"]))


if __name__ == "__main__":
    unittest.main()
