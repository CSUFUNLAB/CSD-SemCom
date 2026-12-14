import copy
import unittest

import torch

from coupled_semantic_distortion.channels.awgn import AWGNChannel
from coupled_semantic_distortion.data.overrides import apply_data_override
from coupled_semantic_distortion.engine.evaluator import evaluate
from coupled_semantic_distortion.models.system import CoupledSemanticCommunicationModel


class P0EvaluationSemanticsTest(unittest.TestCase):
    def test_identical_counterfactual_has_zero_clean_and_paired_noise_distance(self):
        torch.manual_seed(91)
        model = CoupledSemanticCommunicationModel(
            num_classes=4,
            semantic_dim=8,
            channel_dim=4,
            hidden_dim=16,
            use_variational_encoder=True,
        )
        channel = AWGNChannel(snr_db=-2.0)
        x = torch.rand(16, 3, 28, 28)
        batch = {
            "x": x,
            "x_cf": x.clone(),
            "y": torch.arange(16) % 4,
            "style": torch.arange(16) % 4,
            "style_cf": torch.arange(16) % 4,
        }
        metrics = evaluate(model, channel, [batch], "cpu", min_group_count=1)
        self.assertEqual(metrics["cf_metric_semantics_version"], "v2_clean_paired_independent")
        self.assertLess(abs(metrics["cf_clean_prechannel_csd"]), 1e-7)
        self.assertLess(abs(metrics["cf_clean_prechannel_flip_rate"]), 1e-7)
        self.assertLess(abs(metrics["cf_clean_prechannel_z_cosine_distance"]), 1e-7)
        self.assertLess(abs(metrics["cf_paired_awgn_csd"]), 1e-7)
        self.assertLess(abs(metrics["cf_paired_awgn_flip_rate"]), 1e-7)
        self.assertLess(abs(metrics["cf_paired_awgn_z_hat_cosine_distance"]), 1e-7)
        self.assertGreater(metrics["cf_independent_awgn_z_hat_cosine_distance"], 1e-6)
        self.assertEqual(metrics["cf_csd"], metrics["cf_independent_awgn_csd"])
        self.assertEqual(metrics["cf_flip_rate"], metrics["cf_independent_awgn_flip_rate"])

    def test_native_support_override_preserves_all_checkpoint_render_modes(self):
        override = {
            "data": {
                "name": "synthetic_shapes",
                "difficulty": "medium_v3",
                "render_mode": "full_random_style",
                "num_classes": 4,
                "num_styles": 4,
                "train_size": 100,
                "val_size": 100,
                "test_size": 100,
                "train_spurious_prob": 0.0,
                "val_spurious_prob": 0.0,
                "test_spurious_prob": 0.0,
                "style_policy": "uniform",
                "cf_style_policy": "random_nonmatching",
            }
        }
        for render_mode in ["content_only", "style_only", "full_random_style", "full"]:
            checkpoint = {
                "data": {
                    "name": "synthetic_shapes",
                    "difficulty": "medium_v3",
                    "render_mode": render_mode,
                    "num_classes": 4,
                    "num_styles": 4,
                    "train_size": 2000,
                    "val_size": 2000,
                    "test_size": 2000,
                    "style_policy": "cyclic_shift",
                    "val_cf_style_policy": "label_shift",
                    "test_cf_style_policy": "label_shift",
                    "val_cf_style_shift": 2,
                    "test_cf_style_shift": 3,
                }
            }
            effective, metadata = apply_data_override(
                copy.deepcopy(checkpoint),
                override,
                mode="native_support",
            )
            self.assertEqual(effective["data"]["render_mode"], render_mode)
            self.assertEqual(effective["data"]["style_policy"], "uniform")
            self.assertEqual(metadata["checkpoint_render_mode"], render_mode)
            self.assertEqual(metadata["override_render_mode"], "full_random_style")
            self.assertEqual(metadata["effective_render_mode"], render_mode)
            self.assertEqual(metadata["data_override_mode"], "native_support_v1")
            self.assertNotIn("val_cf_style_policy", effective["data"])
            self.assertNotIn("test_cf_style_policy", effective["data"])
            self.assertIn("val_cf_style_policy", metadata["cleared_checkpoint_keys"])

    def test_cross_render_stress_is_explicitly_labelled(self):
        checkpoint = {
            "data": {
                "render_mode": "content_only",
                "num_classes": 4,
                "num_styles": 4,
            }
        }
        override = {
            "data": {
                "render_mode": "full_random_style",
                "num_classes": 4,
                "num_styles": 4,
            }
        }
        effective, metadata = apply_data_override(
            checkpoint,
            override,
            mode="cross_render_stress",
        )
        self.assertEqual(effective["data"]["render_mode"], "full_random_style")
        self.assertEqual(metadata["data_override_mode"], "cross_render_stress_v1")
        self.assertEqual(metadata["effective_render_mode"], "full_random_style")


if __name__ == "__main__":
    unittest.main()
