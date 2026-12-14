import copy, gzip, json, unittest
from pathlib import Path
from scripts.make_lowlabel_manifest import sanitize, read

ROOT = Path(__file__).resolve().parents[1]


class ManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = read(ROOT / "configs/experiments.json")
        cfg = cls.catalog["bn_ce/oxford_ce_shared_seed42"]
        cls.source = read(ROOT / "data" / cfg["data"]["train_manifest"].removeprefix("asset:"))[
            "records"
        ]
        cls.pool = read(ROOT / "data/lowlabel_donor_pool.json.gz")["paths"]

    def test_all_six_assignments_match_saved_manifests(self):
        for seed in range(42, 48):
            cfg = self.catalog[f"lowlabel/oxford_label25_csd_seed{seed}"]
            expected = read(ROOT / "data" / cfg["data"]["train_manifest"].removeprefix("asset:"))[
                "records"
            ]
            actual, indices = sanitize(self.source, seed, self.pool)
            self.assertEqual(actual, expected)
            self.assertEqual(len(indices), 735)

    def test_hidden_categories_cannot_change_assignment(self):
        original, indices = sanitize(self.source, 42, self.pool)
        altered = copy.deepcopy(self.source)
        for i, r in enumerate(altered):
            if i not in indices:
                for k in ["y", "category", "species", "style", "style_cf"]:
                    r[k] = 999999
        changed, _ = sanitize(altered, 42, self.pool)
        self.assertEqual(original, changed)
        for r in altered:
            r["y"] = (int(r["y"]) + 1) % 37
        changed, _ = sanitize(altered, 42, self.pool)
        self.assertEqual(
            [r["background_cf"] for r in original], [r["background_cf"] for r in changed]
        )


if __name__ == "__main__":
    unittest.main()
