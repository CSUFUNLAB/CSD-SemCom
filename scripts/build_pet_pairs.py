#!/usr/bin/env python3
"""Freeze Oxford-Pets-DTD source-identity splits and background pairs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image


SEED = 20260719
STYLE_CLASSES = {0: "striped", 1: "dotted"}
STYLE_CORRELATIONS = {"train": 0.95, "val": 0.5, "test": 0.5}
MIN_HARD_FOREGROUND_FRACTION = 0.01


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_hash(payload: object) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _rank(namespace: str, source_id: str) -> bytes:
    return hashlib.sha256(f"{SEED}:{namespace}:{source_id}".encode("utf-8")).digest()


def _read_pet_list(path: Path) -> list[dict]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        source_id, category, binary_category, species = line.split()
        records.append(
            {
                "source_id": source_id,
                "category": int(category) - 1,
                "y": int(binary_category) - 1,
                "species": int(species) - 1,
            }
        )
    return records


def _index_pet_images(image_root: Path) -> dict[str, Path]:
    paths = sorted(image_root.rglob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"No Oxford pet JPEGs found under {image_root}")
    lookup: dict[str, Path] = {}
    for path in paths:
        if path.stem in lookup:
            raise RuntimeError(
                f"Duplicate Oxford image stem {path.stem}: {lookup[path.stem]} and {path}"
            )
        lookup[path.stem] = path
    return lookup


def _filter_invalid_trimaps(
    records: list[dict],
    *,
    image_lookup: dict[str, Path],
    annotations: Path,
    source_split: str,
) -> tuple[list[dict], list[dict]]:
    kept, excluded = [], []
    for record in records:
        source_id = record["source_id"]
        image_path = image_lookup.get(source_id)
        if image_path is None:
            raise FileNotFoundError(f"Missing official Oxford image: {source_id}.jpg")
        trimap_path = annotations / "trimaps" / f"{source_id}.png"
        if not trimap_path.exists():
            raise FileNotFoundError(trimap_path)
        with Image.open(trimap_path) as handle:
            histogram = handle.convert("L").histogram()
        total = sum(histogram)
        known = histogram[1] + histogram[2] + histogram[3]
        if total <= 0 or known != total:
            unknown_count = total - known
            raise ValueError(
                f"Unexpected Oxford trimap values for {source_id}: "
                f"total={total}, unknown={unknown_count}"
            )
        hard_fraction = histogram[1] / total
        boundary_fraction = histogram[3] / total
        enriched = {
            **record,
            "hard_foreground_fraction": hard_fraction,
            "trimap_boundary_fraction": boundary_fraction,
        }
        if hard_fraction < MIN_HARD_FOREGROUND_FRACTION:
            excluded.append(
                {
                    "source_id": source_id,
                    "source_split": source_split,
                    "reason": "hard_foreground_fraction_below_threshold",
                    "hard_foreground_fraction": hard_fraction,
                    "threshold": MIN_HARD_FOREGROUND_FRACTION,
                }
            )
        else:
            kept.append(enriched)
    return kept, excluded


def _stratified_train_val(records: list[dict]) -> tuple[list[dict], list[dict]]:
    train, val = [], []
    for label in sorted({record["y"] for record in records}):
        group = sorted(
            (record for record in records if record["y"] == label),
            key=lambda record: _rank("pet_train_val", record["source_id"]),
        )
        cutoff = int(round(0.8 * len(group)))
        train.extend(group[:cutoff])
        val.extend(group[cutoff:])
    return sorted(train, key=lambda record: record["source_id"]), sorted(
        val, key=lambda record: record["source_id"]
    )


def _dtd_backgrounds(dtd_root: Path, split: str) -> dict[int, list[Path]]:
    label_file = dtd_root / "labels" / f"{split}1.txt"
    image_root = dtd_root / "images"
    if not label_file.exists():
        raise FileNotFoundError(label_file)
    by_class: dict[str, list[Path]] = {name: [] for name in STYLE_CLASSES.values()}
    for relative in label_file.read_text(encoding="utf-8").splitlines():
        class_name = relative.split("/", 1)[0]
        if class_name in by_class:
            by_class[class_name].append(image_root / relative)
    result = {}
    for style, class_name in STYLE_CLASSES.items():
        paths = sorted(by_class[class_name])
        if not paths or any(not path.exists() for path in paths):
            raise FileNotFoundError(
                f"Missing DTD {split}/{class_name} backgrounds under {image_root}"
            )
        result[style] = paths
    return result


def _assign_styles(records: list[dict], split: str) -> dict[str, int]:
    probability = STYLE_CORRELATIONS[split]
    assignments = {}
    for label in sorted({record["y"] for record in records}):
        group = sorted(
            (record for record in records if record["y"] == label),
            key=lambda record: _rank(f"style_{split}", record["source_id"]),
        )
        aligned_count = int(round(probability * len(group)))
        aligned = {record["source_id"] for record in group[:aligned_count]}
        for record in group:
            assignments[record["source_id"]] = (
                label if record["source_id"] in aligned else 1 - label
            )
    return assignments


def _build_split_manifest(
    *,
    split: str,
    pet_records: list[dict],
    image_lookup: dict[str, Path],
    annotations: Path,
    dtd_root: Path,
    output_path: Path,
) -> dict:
    backgrounds = _dtd_backgrounds(dtd_root, split)
    styles = _assign_styles(pet_records, split)
    records = []
    for pet_record in pet_records:
        source_id = pet_record["source_id"]
        style = styles[source_id]
        style_cf = 1 - style
        factual_candidates = backgrounds[style]
        cf_candidates = backgrounds[style_cf]
        factual_index = int.from_bytes(
            _rank(f"background_{split}_{style}", source_id)[:8], "big"
        ) % len(factual_candidates)
        cf_index = int.from_bytes(
            _rank(f"background_{split}_{style_cf}", source_id)[:8], "big"
        ) % len(cf_candidates)
        record = {
            **pet_record,
            "pet_image": str(image_lookup[source_id]),
            "trimap": str(annotations / "trimaps" / f"{source_id}.png"),
            "style": style,
            "style_cf": style_cf,
            "background_class": STYLE_CLASSES[style],
            "background_cf_class": STYLE_CLASSES[style_cf],
            "background": str(factual_candidates[factual_index]),
            "background_cf": str(cf_candidates[cf_index]),
        }
        for key in ("pet_image", "trimap", "background", "background_cf"):
            if not Path(record[key]).exists():
                raise FileNotFoundError(record[key])
        records.append(record)
    aligned = sum(record["style"] == record["y"] for record in records)
    payload = {
        "artifact_type": "oxford_pets_dtd_pair_manifest_v1",
        # Fixed identifier included in the canonical manifest hash.
        "protocol": "ROBUSTNESS_EXTENSIONS_VIFE_VALIDITY_REAL_INTERVENTION_PROTOCOL.md",
        "split": split,
        "seed": SEED,
        "style_classes": STYLE_CLASSES,
        "target": "binary_cat_dog",
        "requested_style_correlation": STYLE_CORRELATIONS[split],
        "realized_style_correlation": aligned / len(records),
        "minimum_hard_foreground_fraction": MIN_HARD_FOREGROUND_FRACTION,
        "count": len(records),
        "records": records,
    }
    payload["manifest_canonical_sha256"] = _canonical_hash(payload)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("${DATA_ROOT}"),
    )
    parser.add_argument(
        "--pet-root",
        type=Path,
        help="Backward-compatible Oxford root containing images/ and annotations/.",
    )
    parser.add_argument(
        "--pet-image-root",
        type=Path,
        help="Root recursively containing Oxford JPEGs; defaults to PET_ROOT/images.",
    )
    parser.add_argument(
        "--pet-annotation-root",
        type=Path,
        help="Official annotations root; defaults to PET_ROOT/annotations.",
    )
    parser.add_argument(
        "--dtd-root",
        type=Path,
        help="DTD root containing images/ and labels/; defaults below data-root.",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.out_dir}")
    args.out_dir.mkdir(parents=True)

    pet_root = args.pet_root or (args.data_root / "oxford-iiit-pet")
    pet_image_root = args.pet_image_root or (pet_root / "images")
    annotations = args.pet_annotation_root or (pet_root / "annotations")
    dtd_root = args.dtd_root or (args.data_root / "dtd" / "dtd")
    image_lookup = _index_pet_images(pet_image_root)
    trainval_path = annotations / "trainval.txt"
    test_path = annotations / "test.txt"
    official_trainval = _read_pet_list(trainval_path)
    official_test = _read_pet_list(test_path)
    trainval, excluded_trainval = _filter_invalid_trimaps(
        official_trainval,
        image_lookup=image_lookup,
        annotations=annotations,
        source_split="trainval",
    )
    test, excluded_test = _filter_invalid_trimaps(
        official_test,
        image_lookup=image_lookup,
        annotations=annotations,
        source_split="test",
    )
    train, val = _stratified_train_val(trainval)
    split_records = {"train": train, "val": val, "test": test}
    payloads = {
        split: _build_split_manifest(
            split=split,
            pet_records=records,
            image_lookup=image_lookup,
            annotations=annotations,
            dtd_root=dtd_root,
            output_path=args.out_dir / f"{split}_manifest.json",
        )
        for split, records in split_records.items()
    }
    source_sets = {
        split: {record["source_id"] for record in payload["records"]}
        for split, payload in payloads.items()
    }
    if source_sets["train"] & source_sets["val"]:
        raise RuntimeError("train/validation Oxford identities overlap")
    if (source_sets["train"] | source_sets["val"]) & source_sets["test"]:
        raise RuntimeError("trainval/test Oxford identities overlap")
    source_files = [trainval_path, test_path]
    for split in ("train", "val", "test"):
        source_files.append(dtd_root / "labels" / f"{split}1.txt")
    summary = {
        "artifact_type": "oxford_pets_dtd_manifest_bundle_v1",
        # Fixed identifier included in the canonical manifest hash.
        "protocol": "ROBUSTNESS_EXTENSIONS_VIFE_VALIDITY_REAL_INTERVENTION_PROTOCOL.md",
        "seed": SEED,
        "counts": {split: payload["count"] for split, payload in payloads.items()},
        "official_counts_before_trimap_filter": {
            "trainval": len(official_trainval),
            "test": len(official_test),
        },
        "trimap_filter": {
            "minimum_hard_foreground_fraction": MIN_HARD_FOREGROUND_FRACTION,
            "excluded_count": len(excluded_trainval) + len(excluded_test),
            "excluded_records": excluded_trainval + excluded_test,
        },
        "realized_style_correlations": {
            split: payload["realized_style_correlation"] for split, payload in payloads.items()
        },
        "split_manifest_sha256": {
            split: _sha256(args.out_dir / f"{split}_manifest.json") for split in payloads
        },
        "source_files": {
            str(path): {"bytes": path.stat().st_size, "sha256": _sha256(path)}
            for path in source_files
        },
        "identity_overlap": {"train_val": 0, "trainval_test": 0},
        "pet_image_root": str(pet_image_root),
        "pet_annotation_root": str(annotations),
        "dtd_root": str(dtd_root),
    }
    summary["manifest_canonical_sha256"] = _canonical_hash(summary)
    (args.out_dir / "manifest_bundle.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "PASS", **summary["counts"]}))


if __name__ == "__main__":
    main()
