"""Train one materialized CSD experiment in a fresh output directory."""

import argparse
from pathlib import Path

from coupled_semantic_distortion.engine.lowlabel import LowLabelTrainer
from coupled_semantic_distortion.engine.trainer import Trainer
from coupled_semantic_distortion.utils.config import load_json_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    config = load_json_config(parser.parse_args().config)
    target = Path(config["output_dir"])
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"Output is not empty: {target}. Prepare a fresh directory.")
    trainer = LowLabelTrainer if config.get("study", {}).get("id") == "lowlabel" else Trainer
    trainer(config).train()


if __name__ == "__main__":
    main()
