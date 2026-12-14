import hashlib
import json
import platform
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


def _run_text(cmd: list[str], cwd: str | None = None) -> str | None:
    try:
        result = subprocess.run(
            cmd,
            cwd=cwd,
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def collect_run_metadata(run_dir: Path | str | None = None) -> Dict[str, Any]:
    cwd = str(Path(run_dir).resolve()) if run_dir else None
    metadata: Dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "python": sys.version,
        "platform": platform.platform(),
        "git_commit": _run_text(["git", "rev-parse", "HEAD"], cwd=cwd),
        "git_status": _run_text(["git", "status", "--short"], cwd=cwd),
    }
    try:
        import torch

        metadata.update(
            {
                "torch": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "cuda_version": torch.version.cuda,
                "cudnn_version": torch.backends.cudnn.version(),
                "cuda_device_count": torch.cuda.device_count(),
                "cuda_devices": [
                    torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
                ],
            }
        )
    except Exception as exc:
        metadata["torch_error"] = repr(exc)
    return metadata


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_manifest_entry(path: Path | str, git_commit: str | None = None) -> Dict[str, Any]:
    artifact = Path(path)
    return {
        "path": str(artifact),
        "sha256": sha256_file(artifact),
        "size_bytes": artifact.stat().st_size,
        "git_commit": git_commit,
    }


def write_json_artifact(
    path: Path | str,
    data: Dict[str, Any],
    git_commit: str | None = None,
) -> Dict[str, Any]:
    artifact = Path(path)
    write_json(artifact, data)
    entry = artifact_manifest_entry(artifact, git_commit=git_commit)
    write_json(
        artifact.with_suffix(artifact.suffix + ".sha256.json"),
        {
            "artifact": entry,
            "recorded_utc": utc_now_iso(),
        },
    )
    return entry


def finalize_run_metadata(
    path: Path | str,
    started_monotonic: float,
    artifact_paths: list[Path | str],
    status: str,
) -> Dict[str, Any]:
    metadata_path = Path(path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["completed_utc"] = utc_now_iso()
    metadata["wall_time_seconds"] = max(0.0, time.perf_counter() - started_monotonic)
    metadata["status"] = status
    git_commit = metadata.get("git_commit")
    metadata["artifacts"] = [
        artifact_manifest_entry(artifact, git_commit=git_commit)
        for artifact in artifact_paths
        if Path(artifact).exists()
    ]
    write_json(metadata_path, metadata)
    return metadata


def write_json(path: Path | str, data: Dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def append_jsonl(path: Path | str, record: Dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    try:
        import torch

        if torch.is_tensor(value):
            if value.numel() == 1:
                return float(value.detach().cpu().item())
            return value.detach().cpu().tolist()
    except Exception:
        pass
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)
