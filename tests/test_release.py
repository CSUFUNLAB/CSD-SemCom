"""Portable recipe and result integrity checks. No benchmark images required."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import prepare
from coupled_semantic_distortion.data.overrides import apply_data_override
from scripts.summarize import from_draws
from scripts.contamination import canonical_hash


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.catalog = json.loads(prepare.CATALOG.read_text(encoding="utf-8"))

    def config(self, name, out="example", **kwargs):
        path = prepare.prepare(name, self.root / "data", self.root / out, **kwargs)
        return json.loads(path.read_text(encoding="utf-8"))

    def test_primary_contrast(self):
        for seed in range(42, 48):
            a, b = (
                self.config("waterbirds/" + method, method + str(seed), seed=seed)
                for method in ["matched_exposure", "csd"]
            )
            for config in a, b:
                self.assertEqual(config["seed"], seed)
                self.assertTrue(config["train"]["paired_cf_noise"])
                self.assertTrue(config["train"]["always_cf_forward"])
                for key in ["experiment_name", "output_dir", "method"]:
                    config.pop(key)
            self.assertEqual(a["loss"].pop("counterfactual_csd_weight"), 0)
            self.assertEqual(b["loss"].pop("counterfactual_csd_weight"), 0.3)
            self.assertEqual(a, b)

    def test_assignment_identity(self):
        for level in ("000", "010", "025", "050"):
            name = (
                "awgn/pair_contamination_formal/pair_contamination_formal_q" + level + "_csd_seed42"
            )
            data = self.config(name, level)["data"]
            path = Path(data["train_counterfactual_assignment_manifest"])
            m = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(m.pop("manifest_canonical_sha256"), canonical_hash(m))
            self.assertEqual(len(m["records"]), 4795)
            self.assertEqual(m["invalid_count"], sum(not row["valid"] for row in m["records"]))

    def test_oxford_override(self):
        cfg = self.config("evaluation/oxford_full")
        merged, _ = apply_data_override({"data": {"test_manifest_sha256": "old"}}, cfg)
        data = merged["data"]
        self.assertEqual(
            hashlib.sha256(Path(data["test_manifest"]).read_bytes()).hexdigest(),
            data["test_manifest_sha256"],
        )

    def test_afr_chain(self):
        key = next(k for k in self.catalog if k.startswith("awgn/standalone_baselines_afr_formal/"))
        cfg = self.config(key)
        stage = json.loads(Path(cfg["afr"]["stage1_config"]).read_text(encoding="utf-8"))
        self.assertEqual(stage["seed"], cfg["seed"])
        self.assertEqual(
            Path(stage["output_dir"]) / "last.pt", Path(cfg["afr"]["stage1_checkpoint"])
        )

    def test_preserve_existing(self):
        key = "waterbirds/csd"
        self.config(key)
        with self.assertRaises(FileExistsError):
            self.config(key)

    def test_reject_mismatched_seed_and_repeat(self):
        key = next(k for k in self.catalog if k.startswith("lowlabel/") and k.endswith("seed42"))
        with self.assertRaises(ValueError):
            self.config(key, seed=43)
        with self.assertRaises(ValueError):
            self.config("waterbirds/csd", repeat=2)
        self.assertEqual(self.config("cost/task_only", repeat=2)["method"]["cost_repeat"], 2)

    def test_celeba_artifact_seed(self):
        key = next(k for k in self.catalog if "celeba_baselines_formal_mat_seed" in k)
        cfg = self.config(key, seed=45, artifact_root=self.root / "artifacts")
        path = cfg["loss"]["mat_heldout_logits_path"]
        self.assertIn("seed45/xrm_lr1e-03_seed45.pt", Path(path).as_posix())
        self.assertNotIn("seed42", path)

    def test_corrupted_draw_sets(self):
        rows = [dict(draw=i, x=0) for i in range(42001, 42006)]
        for invalid in [rows[:-1], rows + rows[:1]]:
            with self.assertRaises(ValueError):
                from_draws(invalid, ["x"], lambda row: "one")
