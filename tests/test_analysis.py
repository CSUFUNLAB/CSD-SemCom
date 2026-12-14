"""Small controlled fixtures for per-seed comparisons, trends and GPU accounting."""

import copy
import unittest

from scripts.analyze import COST_METRICS, LEVELS, contrast, slopes, training_cost
from scripts.summarize import METRICS


def arm(name, score, level=0):
    seeds = list(range(42, 48))
    return dict(
        method_id=name,
        training_seeds=seeds,
        channel="awgn",
        dataset="waterbirds",
        snr_db=8,
        draws_per_seed=5,
        invalid_fraction=level,
        metrics={m: dict(per_seed_pct={str(s): score for s in seeds}) for m in METRICS},
    )


class AnalysisTests(unittest.TestCase):
    def test_matched_signs_and_units(self):
        report = contrast(arm("paired", 60), arm("control", 58), "waterbirds")
        self.assertEqual(report["metrics"]["acc"]["ci95_pp"], [2, 2])
        self.assertEqual(report["metrics"]["acc"]["favorable_seeds"], 6)
        self.assertEqual(report["metrics"]["cf_paired_awgn_flip_rate"]["favorable_seeds"], 0)

    def test_reject_mixed_protocols(self):
        a = arm("treatment", 80)
        b = arm("control", 60)
        for key, invalid in [
            ("snr_db", -6),
            ("dataset", "other"),
            ("training_seeds", [42]),
            ("draws_per_seed", 3),
        ]:
            changed = copy.deepcopy(b)
            changed[key] = invalid
            with self.assertRaises(ValueError):
                contrast(a, changed, "no_group")
        with self.assertRaises(ValueError):
            contrast(a, arm("control", 60, 0.5), "contamination")

    def test_four_level_slope(self):
        reports = [
            contrast(arm("treatment", 85 - 20 * q, q), arm("control", 70, q), "contamination")
            for q in LEVELS
        ]
        self.assertAlmostEqual(slopes(reports)["acc"]["mean_slope"], -0.2)
        with self.assertRaises(ValueError):
            slopes(reports[::-1])

    def test_timing_comparison_uses_mean_of_each_arm(self):
        rows = [
            dict(method=method, repeat=i, **{k: value * i for k in COST_METRICS})
            for method, value in [
                ("task_only", 2),
                ("matched_pair_exposure_control", 4),
                ("gdro_csd", 5),
            ]
            for i in (1, 2, 3)
        ]
        report = training_cost(rows)
        self.assertEqual(report["paired_over_task"]["energy_joules"], 2)
        self.assertEqual(report["csd_vs_matched_percent"]["seconds_per_step"], 25)
        with self.assertRaises(ValueError):
            training_cost(rows[:-1])


if __name__ == "__main__":
    unittest.main()
