"""Protocol checks using small in-memory fixtures and temporary directories."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.summarize import DRAWS, METRICS, summarize


class SummaryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def run_files(self, seed, score, channel="awgn", method="test"):
        folder = self.root / f"{method}_{seed}"
        folder.mkdir()
        for draw in DRAWS:
            metrics = {name.replace("awgn", channel): score for name in METRICS}
            metrics[f"cf_paired_{channel}_available"] = True
            data = dict(
                split="test",
                channel_noise_seed=draw,
                data_seed=seed,
                snr_db=8,
                dataset="unit",
                method_id=method,
                checkpoint_sha256=f"checkpoint-{seed}",
                metrics=metrics,
            )
            (folder / f"test_{draw}.json").write_text(json.dumps(data))
        return folder

    def test_per_seed_weighting_and_units(self):
        a = self.run_files(42, 0.25)
        b = self.run_files(43, 0.75)
        path = a / "test_42001.json"
        data = json.loads(path.read_text())
        data["metrics"]["acc"] = 0.75
        path.write_text(json.dumps(data))
        summary = summarize([a, b])["metrics"]["acc"]
        self.assertAlmostEqual(summary["mean_pct"], 55)
        self.assertAlmostEqual(summary["sample_sd_pp"], 40 / 2**0.5)

    def test_rayleigh_one_seed(self):
        metrics = summarize([self.run_files(42, 0.25, "rayleigh")])["metrics"]
        self.assertEqual(metrics["cf_paired_rayleigh_both_correct"]["mean_pct"], 25)
        self.assertNotIn("sample_sd_pp", metrics["acc"])

    def test_reject_mixed_inputs(self):
        a = self.run_files(42, 0.25)
        for b in (
            a,
            self.run_files(43, 0.25, "rayleigh"),
            self.run_files(44, 0.25, method="other"),
        ):
            with self.assertRaises(ValueError):
                summarize([a, b])

    def test_reject_inconsistent_draw(self):
        a = self.run_files(42, 0.25)
        path = a / "test_42001.json"
        original = json.loads(path.read_text())
        for key, value in [
            ("checkpoint_sha256", "other"),
            ("split", "val"),
            ("channel_noise_seed", 42002),
            ("snr_db", -2),
        ]:
            path.write_text(json.dumps({**original, key: value}))
            with self.assertRaises(ValueError):
                summarize([a])

    def test_reject_out_of_range(self):
        with self.assertRaises(ValueError):
            summarize([self.run_files(42, 1.1)])
