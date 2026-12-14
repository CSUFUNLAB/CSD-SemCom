#!/usr/bin/env python3
"""Freeze Oxford 37-breed pairs with aligned/misaligned DTD nuisances."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

try:
    from scripts.build_pet_pairs import (
        MIN_HARD_FOREGROUND_FRACTION,
        SEED,
        _filter_invalid_trimaps,
        _index_pet_images,
        _read_pet_list,
    )
except ModuleNotFoundError:  # Direct ``python scripts/...py`` invocation.
    from build_pet_pairs import (
        MIN_HARD_FOREGROUND_FRACTION,
        SEED,
        _filter_invalid_trimaps,
        _index_pet_images,
        _read_pet_list,
    )


DTD37_CLASSES = (
    "banded",
    "blotchy",
    "braided",
    "bubbly",
    "bumpy",
    "chequered",
    "cobwebbed",
    "cracked",
    "crosshatched",
    "crystalline",
    "dotted",
    "fibrous",
    "flecked",
    "freckled",
    "frilly",
    "gauzy",
    "grid",
    "grooved",
    "honeycombed",
    "interlaced",
    "knitted",
    "lacelike",
    "lined",
    "marbled",
    "matted",
    "meshed",
    "paisley",
    "perforated",
    "pitted",
    "pleated",
    "polka-dotted",
    "porous",
    "potholed",
    "scaly",
    "smeared",
    "spiralled",
    "sprinkled",
)
ALIGNMENT_PROBABILITY = {"train": 0.95, "val": 0.5, "test": 0.5}


def canonical_hash(payload: object) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def rank(namespace: str, source_id: str) -> bytes:
    return hashlib.sha256(f"{SEED}:{namespace}:{source_id}".encode()).digest()


def dtd_backgrounds(dtd_root: Path, split: str) -> dict[int, list[Path]]:
    allowed = set(DTD37_CLASSES)
    label_file = dtd_root / "labels" / f"{split}1.txt"
    image_root = dtd_root / "images"
    indexed = {index: [] for index in range(len(DTD37_CLASSES))}
    class_to_index = {name: index for index, name in enumerate(DTD37_CLASSES)}
    for relative in label_file.read_text().splitlines():
        class_name = relative.split("/", 1)[0]
        if class_name in allowed:
            indexed[class_to_index[class_name]].append(image_root / relative)
    for style_id, paths in indexed.items():
        paths.sort()
        if len(paths) != 40 or any(not path.is_file() for path in paths):
            raise RuntimeError(
                f"expected 40 DTD {split}/{DTD37_CLASSES[style_id]} donors, got {len(paths)}"
            )
    return indexed


def assign_alignment(records: list[dict], split: str) -> dict[str, bool]:
    assignments = {}
    for breed in range(37):
        group = sorted(
            (record for record in records if int(record["category"]) == breed),
            key=lambda record: rank(f"breed37_alignment_{split}", record["source_id"]),
        )
        if not group:
            raise RuntimeError(f"breed {breed} is absent from Oxford {split}")
        count = int(round(ALIGNMENT_PROBABILITY[split] * len(group)))
        aligned = {record["source_id"] for record in group[:count]}
        assignments.update(
            {record["source_id"]: record["source_id"] in aligned for record in group}
        )
    return assignments


def stratified_breed_train_val(records: list[dict]) -> tuple[list[dict], list[dict]]:
    train, val = [], []
    for breed in range(37):
        group = sorted(
            (record for record in records if int(record["category"]) == breed),
            key=lambda record: rank("breed37_train_val", record["source_id"]),
        )
        if not group:
            raise RuntimeError(f"breed {breed} is absent from Oxford trainval")
        cutoff = int(round(0.8 * len(group)))
        train.extend(group[:cutoff])
        val.extend(group[cutoff:])
    return sorted(train, key=lambda record: record["source_id"]), sorted(
        val, key=lambda record: record["source_id"]
    )


def nonaligned_style(breed: int, split: str, source_id: str) -> int:
    offset = 1 + int.from_bytes(rank(f"breed37_nonaligned_{split}", source_id)[:8], "big") % 36
    result = (breed + offset) % 37
    if result == breed:
        raise AssertionError("non-aligned DTD style unexpectedly equals breed id")
    return result


def build_split(
    *,
    split: str,
    pet_records: list[dict],
    image_lookup: dict[str, Path],
    annotations: Path,
    dtd_root: Path,
    output: Path,
) -> dict:
    donors = dtd_backgrounds(dtd_root, split)
    alignment = assign_alignment(pet_records, split)
    records = []
    for source in pet_records:
        source_id = source["source_id"]
        breed = int(source["category"])
        is_aligned = alignment[source_id]
        alternate = nonaligned_style(breed, split, source_id)
        texture_style = breed if is_aligned else alternate
        texture_style_cf = alternate if is_aligned else breed
        donor_index = int.from_bytes(
            rank(f"breed37_background_{split}_{texture_style}", source_id)[:8], "big"
        ) % len(donors[texture_style])
        donor_cf_index = int.from_bytes(
            rank(f"breed37_background_cf_{split}_{texture_style_cf}", source_id)[:8], "big"
        ) % len(donors[texture_style_cf])
        background = donors[texture_style][donor_index]
        background_cf = donors[texture_style_cf][donor_cf_index]
        record = {
            **source,
            "binary_family_y": int(source["y"]),
            "breed_within_species": int(source["species"]),
            "y": breed,
            "pet_image": str(image_lookup[source_id]),
            "trimap": str(annotations / "trimaps" / f"{source_id}.png"),
            "style": int(is_aligned),
            "style_cf": int(not is_aligned),
            "alignment": "aligned" if is_aligned else "misaligned",
            "alignment_cf": "misaligned" if is_aligned else "aligned",
            "texture_style_id": texture_style,
            "texture_style_cf_id": texture_style_cf,
            "background_class": DTD37_CLASSES[texture_style],
            "background_cf_class": DTD37_CLASSES[texture_style_cf],
            "background": str(background),
            "background_cf": str(background_cf),
        }
        if record["style"] == record["style_cf"]:
            raise AssertionError("alignment counterfactual did not toggle")
        if record["texture_style_id"] == record["texture_style_cf_id"]:
            raise AssertionError("DTD texture counterfactual did not change")
        records.append(record)
    payload = {
        "artifact_type": "oxford_pets_dtd_pair_manifest_v1",
        "benchmark_variant": "breed37_v2",
        # Fixed identifier included in the canonical manifest hash.
        "protocol": "ROBUSTNESS_EXTENSIONS_VIFE_VALIDITY_REAL_INTERVENTION_PROTOCOL.md",
        "split": split,
        "seed": SEED,
        "target": "oxford_breed_37",
        "num_classes": 37,
        "style_attribute": "breed_texture_alignment",
        "num_styles": 2,
        "style_values": {"0": "misaligned", "1": "aligned"},
        "dtd_style_classes": list(DTD37_CLASSES),
        "breed_to_aligned_dtd_style": {
            str(index): name for index, name in enumerate(DTD37_CLASSES)
        },
        "requested_style_correlation": ALIGNMENT_PROBABILITY[split],
        "realized_style_correlation": sum(record["style"] for record in records) / len(records),
        "minimum_hard_foreground_fraction": MIN_HARD_FOREGROUND_FRACTION,
        "count": len(records),
        "records": records,
    }
    payload["manifest_canonical_sha256"] = canonical_hash(payload)
    output.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pet-image-root", type=Path, required=True)
    parser.add_argument("--pet-annotation-root", type=Path, required=True)
    parser.add_argument("--dtd-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.out_dir}")
    args.out_dir.mkdir(parents=True)
    image_lookup = _index_pet_images(args.pet_image_root)
    trainval_path = args.pet_annotation_root / "trainval.txt"
    test_path = args.pet_annotation_root / "test.txt"
    official_trainval = _read_pet_list(trainval_path)
    official_test = _read_pet_list(test_path)
    trainval, excluded_trainval = _filter_invalid_trimaps(
        official_trainval,
        image_lookup=image_lookup,
        annotations=args.pet_annotation_root,
        source_split="trainval",
    )
    test, excluded_test = _filter_invalid_trimaps(
        official_test,
        image_lookup=image_lookup,
        annotations=args.pet_annotation_root,
        source_split="test",
    )
    train, val = stratified_breed_train_val(trainval)
    split_records = {"train": train, "val": val, "test": test}
    payloads = {
        split: build_split(
            split=split,
            pet_records=records,
            image_lookup=image_lookup,
            annotations=args.pet_annotation_root,
            dtd_root=args.dtd_root,
            output=args.out_dir / f"{split}_manifest.json",
        )
        for split, records in split_records.items()
    }
    source_sets = {
        split: {record["source_id"] for record in payload["records"]}
        for split, payload in payloads.items()
    }
    if (
        source_sets["train"] & source_sets["val"]
        or (source_sets["train"] | source_sets["val"]) & source_sets["test"]
    ):
        raise RuntimeError("Oxford breed37 source identity leakage")
    excluded = excluded_trainval + excluded_test
    bundle = {
        "artifact_type": "oxford_pets_dtd_manifest_bundle_v2",
        "benchmark_variant": "breed37_v2",
        # Fixed identifier included in the canonical manifest hash.
        "protocol": "ROBUSTNESS_EXTENSIONS_VIFE_VALIDITY_REAL_INTERVENTION_PROTOCOL.md",
        "seed": SEED,
        "counts": {split: payload["count"] for split, payload in payloads.items()},
        "num_classes": 37,
        "num_styles": 2,
        "dtd_style_classes": list(DTD37_CLASSES),
        "realized_style_correlations": {
            split: payload["realized_style_correlation"] for split, payload in payloads.items()
        },
        "trimap_filter": {
            "minimum_hard_foreground_fraction": MIN_HARD_FOREGROUND_FRACTION,
            "excluded_count": len(excluded),
            "excluded_records": excluded,
        },
        "identity_overlap": {"train_val": 0, "trainval_test": 0},
        "split_manifest_sha256": {
            split: sha256_file(args.out_dir / f"{split}_manifest.json") for split in payloads
        },
        "source_files": {
            str(path): {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for path in (
                trainval_path,
                test_path,
                args.dtd_root / "labels" / "train1.txt",
                args.dtd_root / "labels" / "val1.txt",
                args.dtd_root / "labels" / "test1.txt",
            )
        },
        "pet_image_root": str(args.pet_image_root),
        "pet_annotation_root": str(args.pet_annotation_root),
        "dtd_root": str(args.dtd_root),
    }
    bundle["manifest_canonical_sha256"] = canonical_hash(bundle)
    (args.out_dir / "manifest_bundle.json").write_text(json.dumps(bundle, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "variant": "breed37_v2", **bundle["counts"]}))


if __name__ == "__main__":
    main()
