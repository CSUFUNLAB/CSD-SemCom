#!/usr/bin/env python3
"""Measure paired training cost with GPU power sampling."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path


def integrate_power_samples(
    samples: list[tuple[float, float]],
    start_unix: float,
    end_unix: float,
) -> float:
    """Trapezoid-integrate watts over a clipped measurement window."""

    if end_unix <= start_unix:
        raise ValueError("power integration end must be after start")
    ordered = sorted(samples)
    if len(ordered) < 2:
        raise ValueError("at least two power samples are required")
    energy_joules = 0.0
    covered_seconds = 0.0
    for (left_t, left_w), (right_t, right_w) in zip(ordered, ordered[1:]):
        clipped_left = max(left_t, start_unix)
        clipped_right = min(right_t, end_unix)
        if clipped_right <= clipped_left:
            continue
        duration = clipped_right - clipped_left
        interval = right_t - left_t
        if interval <= 0:
            continue
        left_fraction = (clipped_left - left_t) / interval
        right_fraction = (clipped_right - left_t) / interval
        clipped_left_w = left_w + left_fraction * (right_w - left_w)
        clipped_right_w = left_w + right_fraction * (right_w - left_w)
        energy_joules += 0.5 * (clipped_left_w + clipped_right_w) * duration
        covered_seconds += duration
    requested = end_unix - start_unix
    if covered_seconds < 0.95 * requested:
        raise ValueError(f"power samples cover only {covered_seconds:.3f}/{requested:.3f} seconds")
    return energy_joules


def _gpu_compute_processes(gpu_index: int) -> list[dict[str, str]]:
    command = [
        "nvidia-smi",
        "--query-compute-apps=pid,process_name,gpu_uuid",
        "--format=csv,noheader,nounits",
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    uuid_result = subprocess.run(
        [
            "nvidia-smi",
            f"--id={gpu_index}",
            "--query-gpu=uuid",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    wanted_uuid = uuid_result.stdout.strip()
    processes = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",", 2)]
        if len(parts) == 3 and parts[2] == wanted_uuid:
            processes.append({"pid": parts[0], "process_name": parts[1], "gpu_uuid": parts[2]})
    return processes


class PowerSampler:
    def __init__(self, gpu_index: int, interval_ms: int):
        self.gpu_index = gpu_index
        self.interval_ms = interval_ms
        self.samples: list[tuple[float, float]] = []
        self.process: subprocess.Popen[str] | None = None
        self.thread: threading.Thread | None = None
        self.error: str | None = None

    def start(self) -> None:
        command = [
            "nvidia-smi",
            f"--id={self.gpu_index}",
            "--query-gpu=power.draw",
            "--format=csv,noheader,nounits",
            f"--loop-ms={self.interval_ms}",
        ]
        self.process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

        def read_samples() -> None:
            assert self.process is not None and self.process.stdout is not None
            try:
                for line in self.process.stdout:
                    try:
                        watts = float(line.strip().split()[0])
                    except (ValueError, IndexError):
                        continue
                    self.samples.append((time.time(), watts))
            except Exception as exc:  # pragma: no cover - defensive thread boundary
                self.error = repr(exc)

        self.thread = threading.Thread(target=read_samples, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        if self.process is None:
            return
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=5)
        if self.thread is not None:
            self.thread.join(timeout=5)
        if self.error is not None:
            raise RuntimeError(f"power sampler failed: {self.error}")


def _write_power_csv(path: Path, samples: list[tuple[float, float]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["unix_time", "power_watts"], lineterminator="\n"
        )
        writer.writeheader()
        for unix_time, watts in samples:
            writer.writerow({"unix_time": f"{unix_time:.9f}", "power_watts": f"{watts:.6f}"})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--gpu-index", type=int, required=True)
    parser.add_argument("--interval-ms", type=int, default=100)
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()
    if args.interval_ms > 100 or args.interval_ms <= 0:
        raise ValueError("RobustnessExtensions protocol requires a power interval in (0, 100] ms")
    if args.out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.out_dir}")
    args.out_dir.mkdir(parents=True)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    inventory = manifest.get("inventory")
    if not isinstance(inventory, list) or not inventory:
        raise ValueError("manifest.inventory must be a non-empty list")
    records = []
    project_root = Path.cwd()
    for item in inventory:
        existing = _gpu_compute_processes(args.gpu_index)
        if existing:
            raise RuntimeError(
                f"GPU {args.gpu_index} is not exclusive; refusing energy benchmark: {existing}"
            )
        config_path = Path(item["config"])
        config = json.loads(config_path.read_text(encoding="utf-8"))
        benchmark = config.get("benchmark", {})
        if benchmark != {
            "enabled": True,
            "epoch": 1,
            "warmup_steps": 50,
            "measure_steps": 500,
        }:
            raise ValueError(f"non-frozen benchmark block in {config_path}: {benchmark}")
        name = str(config["experiment_name"])
        run_evidence = args.out_dir / name
        run_evidence.mkdir()
        sampler = PowerSampler(args.gpu_index, args.interval_ms)
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = str(args.gpu_index)
        log_path = run_evidence / "train.log"
        sampler.start()
        try:
            with log_path.open("w", encoding="utf-8") as log_handle:
                completed = subprocess.run(
                    [args.python, "train.py", "--config", str(config_path)],
                    cwd=project_root,
                    env=environment,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
        finally:
            sampler.stop()
        _write_power_csv(run_evidence / "power_samples.csv", sampler.samples)
        if completed.returncode != 0:
            failure = {
                "method": item.get("method"),
                "repeat": item.get("repeat"),
                "config": str(config_path),
                "returncode": completed.returncode,
                "status": "failed",
            }
            (run_evidence / "cost_record.json").write_text(
                json.dumps(failure, indent=2) + "\n", encoding="utf-8"
            )
            raise RuntimeError(f"benchmark training failed for {name}; see {log_path}")

        metrics_path = Path(config["output_dir"]) / "metrics.jsonl"
        epochs = [
            json.loads(line)
            for line in metrics_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        benchmark_rows = [row for row in epochs if row.get("train_benchmark_enabled")]
        natural_rows = [
            row
            for row in epochs
            if int(row.get("epoch", -1)) == 2 and not row.get("train_benchmark_enabled")
        ]
        if len(benchmark_rows) != 1 or len(natural_rows) != 1:
            raise RuntimeError(f"expected one steady-state and one natural epoch record for {name}")
        metrics = benchmark_rows[0]
        natural_metrics = natural_rows[0]
        start_unix = float(metrics["train_benchmark_measurement_start_unix"])
        end_unix = float(metrics["train_benchmark_measurement_end_unix"])
        energy_joules = integrate_power_samples(sampler.samples, start_unix, end_unix)
        in_window = [watts for stamp, watts in sampler.samples if start_unix <= stamp <= end_unix]
        record = {
            "status": "complete",
            "method": item.get("method"),
            "repeat": item.get("repeat"),
            "config": str(config_path),
            "output_dir": config["output_dir"],
            "gpu_index": args.gpu_index,
            "power_interval_ms": args.interval_ms,
            "power_sample_count": len(in_window),
            "energy_joules": energy_joules,
            "mean_power_watts": sum(in_window) / len(in_window),
            "peak_power_watts": max(in_window),
            "elapsed_seconds": metrics["train_benchmark_elapsed_seconds"],
            "seconds_per_step": metrics["train_benchmark_seconds_per_step"],
            "examples_per_second": metrics["train_benchmark_examples_per_second"],
            "forward_images_per_second": metrics["train_benchmark_forward_images_per_second"],
            "peak_memory_allocated_bytes": metrics["train_benchmark_peak_memory_allocated_bytes"],
            "peak_memory_reserved_bytes": metrics["train_benchmark_peak_memory_reserved_bytes"],
            "benchmark_loop_wall_seconds": metrics["train_benchmark_full_epoch_wall_seconds"],
            "natural_epoch_wall_seconds": natural_metrics["train_full_epoch_wall_seconds"],
            "natural_epoch_examples_per_second": natural_metrics[
                "train_full_epoch_examples_per_second"
            ],
        }
        records.append(record)
        (run_evidence / "cost_record.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )

    (args.out_dir / "cost_records.json").write_text(
        json.dumps(records, indent=2) + "\n", encoding="utf-8"
    )
    with (args.out_dir / "cost_records.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps({"status": "PASS", "records": len(records)}))


if __name__ == "__main__":
    main()
