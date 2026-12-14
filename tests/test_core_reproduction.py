"""Engineering fixtures only: these generated values are not experiment results."""

import copy
import gzip
import json
from pathlib import Path
import statistics
import tempfile
import unittest
from unittest.mock import patch

from scripts import reproduce as r
from scripts import stage_oxford as stage


def artifact(path):
    return {"path": str(path), "size_bytes": path.stat().st_size, "sha256": r.digest(path)}


def seal(draw):
    sidecar = draw.with_suffix(".json.sha256.json")
    sidecar.write_text(json.dumps({"artifact": artifact(draw)}), encoding="utf-8")


class CoreReproductionTests(unittest.TestCase):
    def fixture(self, root, seeds=(42, 43)):
        plan_path = r.make_plan("waterbirds", "matched", list(seeds), root / "data", root / "run")
        plan = r.read(plan_path)
        for i, run in enumerate(plan["runs"]):
            cp = Path(run["checkpoint"])
            cp.parent.mkdir(parents=True)
            cp.write_bytes(f"unit-test checkpoint {i}".encode())
            c = r.read(run["config"])
            r.write_new(
                cp.parent / "summary.json",
                {
                    "epoch": c["train"]["epochs"],
                    "seed": run["seed"],
                    "checkpoint_selection": "validation_only",
                    "config": c,
                },
            )
            r.write_new(
                cp.parent / "metadata.json",
                {
                    "status": "complete",
                    "artifacts": [artifact(cp), artifact(cp.parent / "summary.json")],
                },
            )
            for j, draw in enumerate(plan["draws"]):
                values = {m: (i + j + 1) / 100 for m in r.METRICS}
                values["cf_paired_awgn_available"] = True
                values["collapse"] = i == 0 and j == 0
                r.write_new(
                    r.eval_path(run, draw),
                    {
                        "artifact_type": "external_evaluation_v2",
                        "split": "test",
                        "data_seed": run["seed"],
                        "channel_noise_seed": draw,
                        "checkpoint": str(cp),
                        "checkpoint_sha256": r.digest(cp),
                        "checkpoint_config_sha256": r.config_digest(c),
                        "effective_channel": {"name": "awgn", "snr_db": 8.0},
                        "data_config": None,
                        "metrics": values,
                    },
                )
                seal(r.eval_path(run, draw))
        return plan_path, plan

    def test_matched_recipes_differ_only_in_pair_weight(self):
        catalog = r.read(r.ROOT / "configs/experiments.json")
        for dataset in ("waterbirds", "oxford"):
            a = copy.deepcopy(catalog[dataset + "/matched_exposure"])
            b = copy.deepcopy(catalog[dataset + "/csd"])
            for x in (a, b):
                for key in ("experiment_name", "method"):
                    x.pop(key)
            self.assertEqual(a["loss"]["counterfactual_csd_weight"], 0)
            self.assertEqual(b["loss"]["counterfactual_csd_weight"], 0.3)
            b["loss"]["counterfactual_csd_weight"] = 0
            self.assertEqual(a, b)

    def test_draws_average_within_seed_and_sample_sd_across_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, plan = self.fixture(root)
            result = r.aggregate(path, root / "summary")
            obj = result["summary"]["waterbirds/matched_exposure"]["acc"]
            self.assertAlmostEqual(obj["mean"], 0.035)
            self.assertAlmostEqual(obj["sample_std"], statistics.stdev([0.03, 0.04]))
            self.assertAlmostEqual(result["csd_minus_matched"]["acc"]["mean_difference"], 0.02)
            self.assertEqual(result["collapse_draw_count"], 1)
            with self.assertRaises(FileExistsError):
                r.aggregate(path, root / "summary")

    def test_one_seed_has_no_sample_sd_or_confirmation_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, _ = self.fixture(root, seeds=(42,))
            result = r.aggregate(path, root / "summary")
            self.assertTrue(result["single_seed_smoke_only"])
            self.assertIsNone(result["summary"]["waterbirds/csd"]["acc"]["sample_std"])

    def test_evaluation_sha_sidecars_are_not_extra_draws(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, plan = self.fixture(root)
            for run in plan["runs"]:
                for d in plan["draws"]:
                    self.assertTrue(r.eval_path(run, d).with_suffix(".json.sha256.json").is_file())
            result = r.aggregate(path, root / "summary")
            self.assertEqual(len(result["input_provenance"]), 20)

    def test_aggregate_rejects_mixed_or_incomplete_evaluations(self):
        changes = [
            ("split", "val"),
            ("data_seed", 99),
            ("channel_noise_seed", 99),
            ("effective_channel", {"name": "awgn", "snr_db": -2}),
            ("checkpoint_sha256", "wrong"),
            ("data_config", "unexpected"),
            ("checkpoint_config_sha256", "wrong"),
            ("data_config_sha256", "wrong"),
            ("evaluation_manifest_sha256", "wrong"),
        ]
        for key, value in changes:
            with self.subTest(key=key), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                path, plan = self.fixture(root)
                f = r.eval_path(plan["runs"][0], 42001)
                a = r.read(f)
                a[key] = value
                f.write_text(json.dumps(a))
                seal(f)
                with self.assertRaises(ValueError):
                    r.aggregate(path, root / "summary")
        for action in ("missing", "extra", "nonfinite", "reused_checkpoint"):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                path, plan = self.fixture(root)
                run = plan["runs"][0]
                f = r.eval_path(run, 42001)
                if action == "missing":
                    f.unlink()
                elif action == "extra":
                    (f.parent / "draw_99999.json").write_bytes(f.read_bytes())
                elif action == "nonfinite":
                    a = r.read(f)
                    a["metrics"]["acc"] = float("nan")
                    f.write_text(json.dumps(a))
                    seal(f)
                else:
                    a = Path(plan["runs"][0]["checkpoint"])
                    b = Path(plan["runs"][1]["checkpoint"])
                    b.write_bytes(a.read_bytes())
                    for d in plan["draws"]:
                        x = r.eval_path(plan["runs"][1], d)
                        v = r.read(x)
                        v["checkpoint_sha256"] = r.digest(b)
                        x.write_text(json.dumps(v))
                with self.assertRaises(ValueError):
                    r.aggregate(path, root / "summary")

    def test_plan_rejects_changed_config_and_duplicate_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                r.make_plan("waterbirds", "matched", [42, 42], root, root / "bad")
            path, plan = self.fixture(root)
            p = Path(plan["runs"][0]["config"])
            p.write_text("{}")
            with self.assertRaises(ValueError):
                r.load_plan(path)

    def test_failed_or_short_training_and_rebound_checkpoint_rejected(self):
        for action in ("failed", "short", "checkpoint_path"):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                path, plan = self.fixture(root)
                run = plan["runs"][0]
                if action == "failed":
                    p = Path(run["checkpoint"]).parent / "metadata.json"
                    p.write_text('{"status":"failed"}')
                elif action == "short":
                    p = Path(run["checkpoint"]).parent / "summary.json"
                    v = r.read(p)
                    v["epoch"] = 1
                    p.write_text(json.dumps(v))
                else:
                    run["checkpoint"] = plan["runs"][1]["checkpoint"]
                    path.write_text(json.dumps(plan))
                with self.assertRaises(ValueError):
                    r.aggregate(path, root / "summary")

    def test_reversed_arm_labels_and_stale_evaluations_are_rejected(self):
        for action in ("labels", "stale_draw", "missing_checksum", "substituted_best"):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                path, plan = self.fixture(root, seeds=(42,))
                first, second = plan["runs"]
                draw = r.eval_path(first, 42001)
                if action == "labels":
                    first["method"], second["method"] = second["method"], first["method"]
                    path.write_text(json.dumps(plan))
                elif action == "stale_draw":
                    a = r.read(draw)
                    a["metrics"]["acc"] = 0.99
                    draw.write_text(json.dumps(a))
                elif action == "missing_checksum":
                    draw.with_suffix(".json.sha256.json").unlink()
                else:
                    cp = Path(first["checkpoint"])
                    cp.write_bytes(b"substituted checkpoint")
                    for seed in plan["draws"]:
                        f = r.eval_path(first, seed)
                        a = r.read(f)
                        a["checkpoint_sha256"] = r.digest(cp)
                        f.write_text(json.dumps(a))
                        seal(f)
                with self.assertRaises(ValueError):
                    r.aggregate(path, root / "summary")

    def test_paired_bootstrap_uses_seed_differences(self):
        self.assertIsNone(r.paired_interval([0.1]))
        self.assertEqual(r.paired_interval([0.25, 0.25, 0.25]), [0.25, 0.25])
        lo, hi = r.paired_interval([-1.0, 0.0, 1.0])
        self.assertLess(lo, 0.0)
        self.assertGreater(hi, 0.0)

    def test_oxford_plan_has_quarantined_test_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = r.make_plan("oxford", "matched", [42], root / "images", root / "run")
            plan = r.load_plan(path)
            for run in plan["runs"]:
                self.assertNotIn("test_manifest", r.read(run["config"])["data"])
            self.assertIn("test_manifest", r.read(plan["evaluation_override"])["data"])

    def test_staging_preserves_bytes_and_rejects_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "repo/data"
            data.mkdir(parents=True)
            sources = {
                "pet_image": "pets/a.jpg",
                "trimap": "trimaps/a.png",
                "background": "dtd/banded/a.jpg",
                "background_cf": "dtd/lined/b.jpg",
            }
            rows = {k: "${DATA_ROOT}/frozen/" + v for k, v in sources.items()}
            for split in ("train", "val", "test", "partial_seed42"):
                (data / f"oxford_{split}.json.gz").write_bytes(
                    gzip.compress(json.dumps({"records": [rows]}).encode())
                )
            (data / "waterbirds_not_an_oxford_file.json.gz").write_bytes(gzip.compress(b"{}"))
            for v in sources.values():
                f = root / "sources" / v
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(v.encode())
            args = [
                root / "sources/pets",
                root / "sources/trimaps",
                root / "sources/dtd",
                root / "staged",
            ]
            with patch.object(stage, "ROOT", root / "repo"):
                self.assertEqual(stage.stage(*args, dry_run=True), 4)
                self.assertFalse((root / "staged").exists())
                self.assertEqual(stage.stage(*args), 4)
                self.assertEqual((root / "staged/frozen/pets/a.jpg").read_bytes(), b"pets/a.jpg")
                with self.assertRaises(FileExistsError):
                    stage.stage(*args)


if __name__ == "__main__":
    unittest.main()
