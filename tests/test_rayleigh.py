"""Distribution, communication-law, pairing and evaluator regression checks."""

import importlib.util
import json
import math
from pathlib import Path
import sys
import unittest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coupled_semantic_distortion.channels.fading import RayleighFadingChannel
from coupled_semantic_distortion.channels.awgn import AWGNChannel
from coupled_semantic_distortion.models.system import CoupledSemanticCommunicationModel
from coupled_semantic_distortion.engine.evaluator import evaluate

torch.set_num_threads(2)
REPORT = {}


class ChannelTests(unittest.TestCase):
    def test_distribution_and_bpsk(self):
        generator = torch.Generator().manual_seed(20261029)
        n = 600000
        g = torch.randn(n, 2, generator=generator, dtype=torch.float64)
        h = RayleighFadingChannel.amplitude(g)
        power = float(h.square().mean())
        self.assertLess(abs(power - 1), 0.008)
        cdf = {}
        for threshold in [0.1, 0.3, 0.5, 1.0, 2.0]:
            actual = float((h < threshold).double().mean())
            expected = 1 - math.exp(-(threshold**2))
            self.assertLess(abs(actual - expected), 0.003)
            cdf[str(threshold)] = {"actual": actual, "expected": expected}
        eps = torch.randn(n, 1, generator=generator, dtype=torch.float64)
        gamma = 10**0.8
        rx = RayleighFadingChannel(8.0)(torch.ones_like(eps), eps, g)
        actual = float((rx < 0).double().mean())
        # Real-coordinate SNR gamma=Es/variance(n)=2 Eb/N0 for BPSK.
        expected = 0.5 * (1 - math.sqrt(gamma / (gamma + 2)))
        self.assertLess(abs(actual - expected), 0.0015)
        REPORT["distribution"] = {
            "mean_power": power,
            "cdf": cdf,
            "bpsk_ber": actual,
            "analytic_bpsk_ber": expected,
            "samples": n,
        }

    def test_fixed_noise_and_deep_fades(self):
        x = torch.ones(3, 16, dtype=torch.float64)
        eps = torch.ones_like(x)
        amplitudes = torch.tensor([[0.01], [0.1], [1.0]], dtype=torch.float64)
        g = amplitudes.repeat(1, 2)
        sigma = 10 ** (-8 / 20)
        y = RayleighFadingChannel(8.0, False)(x, eps, g)
        torch.testing.assert_close(y - amplitudes * x, torch.full_like(x, sigma))
        r = RayleighFadingChannel(8.0)(x, eps, g)
        torch.testing.assert_close(r - x, sigma * eps / amplitudes)
        self.assertAlmostEqual(float((r[0, 0] - 1) / (r[2, 0] - 1)), 100.0)
        REPORT["deep_fading_noise_amplification"] = (
            "100x amplitude at h=0.01 vs h=1; fixed pre-equalization noise"
        )

    def test_pair_coupling_and_gradients(self):
        torch.manual_seed(7)
        x = torch.randn(9, 16, requires_grad=True)
        eps = torch.randn_like(x)
        g = torch.randn(9, 2)
        c = RayleighFadingChannel()
        y = c(x, eps, g)
        z = c(x, eps, g)
        self.assertTrue(torch.equal(y, z))
        delta = torch.randn_like(x)
        torch.testing.assert_close(c(x + delta, eps, g) - y, delta, atol=2e-6, rtol=2e-6)
        y.sum().backward()
        torch.testing.assert_close(x.grad, torch.ones_like(x))
        with self.assertRaises(ValueError):
            c(x, eps, torch.ones(9, 1))

    def test_awgn_source_unchanged(self):
        x = torch.tensor([[1.0, -1.0], [2.0, -2.0]])
        eps = torch.tensor([[0.1, 0.2], [0.3, 0.4]])
        torch.testing.assert_close(
            AWGNChannel(8.0)(x, eps),
            x + eps * x.square().mean(1, keepdim=True).sqrt() * 10 ** (-8 / 20),
        )

    def test_evaluator_and_model_interface(self):
        torch.manual_seed(2)
        model = CoupledSemanticCommunicationModel(
            num_classes=2,
            semantic_dim=8,
            channel_dim=4,
            hidden_dim=16,
            use_variational_encoder=False,
        )
        x = torch.randn(4, 3, 32, 32)
        batch = {
            "x": x,
            "x_cf": x.clone(),
            "y": torch.tensor([0, 0, 1, 1]),
            "style": torch.tensor([0, 1, 0, 1]),
        }
        metrics = evaluate(model, RayleighFadingChannel(), [batch], "cpu", min_group_count=1)
        self.assertTrue(metrics["cf_paired_rayleigh_available"])
        self.assertFalse(metrics["cf_paired_awgn_available"])
        self.assertEqual(metrics["cf_paired_rayleigh_flip_rate"], 0)
        self.assertNotIn("cf_paired_awgn_flip_rate", metrics)
        metrics_awgn = evaluate(model, AWGNChannel(), [batch], "cpu", min_group_count=1)
        self.assertEqual(metrics_awgn["cf_paired_awgn_flip_rate"], 0)
        self.assertFalse(metrics_awgn["cf_paired_rayleigh_available"])


if __name__ == "__main__":
    unittest.main()
