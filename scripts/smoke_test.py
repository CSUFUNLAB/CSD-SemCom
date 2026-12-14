"""Exercise training, checkpoint selection and five evaluations on small CPU fixtures."""

import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prepare import EXAMPLE, prepare
from scripts.summarize import DRAWS, summarize


def main():
    import argparse
    import torch
    import train
    import evaluate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix="csd_smoke_") as tmp:
        run = Path(tmp) / "shapes"
        path = prepare(EXAMPLE, tmp, run)
        config = json.loads(path.read_text(encoding="utf-8"))
        config["device"] = "cpu"
        config["data"].update(train_size=64, val_size=32, test_size=32, batch_size=16)
        config["train"].update(
            epochs=1, csd_warmup_epochs=0, csd_ramp_epochs=1, final_test_after_freeze=False
        )
        path.write_text(json.dumps(config), encoding="utf-8")
        with patch.object(sys, "argv", ["train.py", "--config", str(path)]):
            train.main()
        for draw in sorted(DRAWS):
            args = [
                "evaluate.py",
                "--checkpoint",
                str(run / "run" / "best.pt"),
                "--device",
                "cpu",
                "--split",
                "test",
                "--snr-db",
                "8",
                "--channel-noise-seed",
                str(draw),
                "--out",
                str(run / f"test_{draw}.json"),
            ]
            with patch.object(sys, "argv", args):
                evaluate.main()
        summary = summarize([run])
        if summary["training_seeds"] != [42] or len(summary["metrics"]) != 4:
            raise RuntimeError("Unexpected smoke-test summary")
        print("PASS. The short CPU workflow produced five draws and four metrics.")
        print("Generated fixtures are for software testing only.")


if __name__ == "__main__":
    main()
