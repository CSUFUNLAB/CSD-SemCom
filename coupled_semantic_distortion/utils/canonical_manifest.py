"""Canonical JSON and manifest hashing helpers.

These helpers deliberately separate three identities:

- raw file SHA256: exact bytes on this checkout, useful for local provenance;
- Git blob OID: committed file identity, useful for repository provenance;
- canonical semantic SHA256: JSON meaning after deterministic serialization,
  line-ending normalization, key-order normalization, and path separator
  normalization for path-like fields.

The canonical hash is not a replacement for raw/Git provenance.  It exists so
Windows and Linux can agree that the same screening config matrix has the same
semantic identity even when checkout line endings or path separators differ.
"""

from __future__ import annotations

import hashlib
import json
import posixpath
import subprocess
from pathlib import Path
from typing import Any


CANONICAL_JSON_POLICY = {
    "encoding": "utf-8",
    "json_sort_keys": True,
    "json_separators": [",", ":"],
    "terminal_newline": "lf",
    "ensure_ascii": False,
    "allow_nan": False,
    "path_policy": "repo_relative_posix_for_manifest_paths_and_path_like_config_fields",
}

VOLATILE_MANIFEST_FIELDS = {
    "created_utc",
    "generated_utc",
    "recorded_utc",
    "manifest_canonical_sha256",
}

RAW_PROVENANCE_FIELDS = {
    "base_config_sha256",
    "base_config_raw_sha256",
    "base_config_git_blob_oid",
    "config_sha256",
    "config_raw_sha256",
    "config_git_blob_oid",
}


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize JSON deterministically as UTF-8 with one trailing LF."""

    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def canonical_json_sha256(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def normalize_posix_path(value: str) -> str:
    """Normalize an equivalent Windows/POSIX path string into POSIX spelling."""

    normalized = value.replace("\\", "/")
    normalized = posixpath.normpath(normalized)
    if normalized == ".":
        return "."
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def repo_relative_posix(path: Path | str, repo_root: Path | str | None = None) -> str:
    """Return a stable repo-relative POSIX path when possible."""

    path_obj = Path(path)
    if repo_root is not None:
        root = Path(repo_root).resolve()
        try:
            if path_obj.is_absolute():
                path_obj = path_obj.resolve().relative_to(root)
        except Exception:
            pass
    return normalize_posix_path(str(path_obj))


def _is_path_like_key(key: str) -> bool:
    lowered = key.lower()
    return (
        lowered in {"path", "dir", "file", "root", "output_dir", "config_dir"}
        or lowered.endswith("_path")
        or lowered.endswith("_dir")
        or lowered.endswith("_file")
        or lowered.endswith("_root")
    )


def canonicalize_json_semantics(value: Any, key_path: tuple[str, ...] = ()) -> Any:
    """Normalize JSON semantics before hashing.

    Dict key order and whitespace are ignored by JSON parsing/serialization.
    Strings are preserved except values under path-like keys, where equivalent
    path separators are canonicalized to POSIX.
    """

    if isinstance(value, dict):
        return {
            str(key): canonicalize_json_semantics(item, (*key_path, str(key)))
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [canonicalize_json_semantics(item, key_path) for item in value]
    if isinstance(value, str) and key_path and _is_path_like_key(key_path[-1]):
        return normalize_posix_path(value)
    return value


def semantic_json_hash_from_text(text: str) -> str:
    return canonical_json_sha256(canonicalize_json_semantics(json.loads(text)))


def semantic_json_hash_file(path: Path | str) -> str:
    return semantic_json_hash_from_text(Path(path).read_text(encoding="utf-8"))


def git_blob_oid(repo_relative_path: str, repo_root: Path | str | None = None) -> str | None:
    """Return the committed Git blob OID for a path, or None if unavailable."""

    cwd = str(repo_root) if repo_root is not None else None
    prefix_result = subprocess.run(
        ["git", "rev-parse", "--show-prefix"],
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
    )
    prefix = prefix_result.stdout.strip() if prefix_result.returncode == 0 else ""
    candidates = [normalize_posix_path(f"{prefix}{repo_relative_path}")]
    raw_path = normalize_posix_path(repo_relative_path)
    if raw_path not in candidates:
        candidates.append(raw_path)

    for candidate in candidates:
        result = subprocess.run(
            ["git", "rev-parse", f"HEAD:{candidate}"],
            cwd=cwd,
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    return None


def manifest_identity_payload(manifest: dict[str, Any]) -> dict[str, Any]:
    """Extract the deterministic semantic identity payload from a manifest."""

    payload: dict[str, Any] = {}
    for key, value in manifest.items():
        if key in VOLATILE_MANIFEST_FIELDS or key in RAW_PROVENANCE_FIELDS:
            continue
        if key == "canonicalization":
            payload[key] = value
            continue
        if key == "hash_roles":
            payload[key] = value
            continue
        if key == "inventory":
            payload[key] = []
            for entry in value:
                identity_entry = {}
                for entry_key, entry_value in entry.items():
                    if entry_key in RAW_PROVENANCE_FIELDS:
                        continue
                    if entry_key in {"config_path", "output_dir"} and isinstance(entry_value, str):
                        identity_entry[entry_key] = normalize_posix_path(entry_value)
                    else:
                        identity_entry[entry_key] = canonicalize_json_semantics(
                            entry_value, (entry_key,)
                        )
                payload[key].append(identity_entry)
            continue
        if key in {"base_config", "config_dir"} and isinstance(value, str):
            payload[key] = normalize_posix_path(value)
        else:
            payload[key] = canonicalize_json_semantics(value, (key,))
    return payload


def manifest_identity_sha256(manifest: dict[str, Any]) -> str:
    return canonical_json_sha256(manifest_identity_payload(manifest))
