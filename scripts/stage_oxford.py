"""Copy official Oxford/DTD images into the fixed manifest layout; never alter labels."""

import argparse
import gzip
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def stage(pet_images, trimaps, dtd_images, output, dry_run=False):
    roots = {
        "pet_image": Path(pet_images),
        "trimap": Path(trimaps),
        "background": Path(dtd_images),
        "background_cf": Path(dtd_images),
    }
    output = Path(output).resolve()
    pairs = {}
    files = sorted((ROOT / "data").glob("oxford_*.json.gz"))
    required = {f"oxford_{split}.json.gz" for split in ("train", "val", "test")}
    missing_manifests = required.difference(path.name for path in files)
    if missing_manifests:
        raise FileNotFoundError(f"Missing Oxford manifests: {sorted(missing_manifests)}")
    for file in files:
        manifest = json.loads(gzip.decompress(file.read_bytes()))
        for row in manifest["records"]:
            for key in roots:
                raw = row[key]
                if not raw.startswith("${DATA_ROOT}/"):
                    raise ValueError("Unexpected manifest root")
                relative = Path(raw.removeprefix("${DATA_ROOT}/"))
                target = (output / relative).resolve()
                if not target.is_relative_to(output):
                    raise ValueError("Manifest target outside requested root")
                source = roots[key] / (
                    Path(*relative.parts[-2:]) if key.startswith("background") else relative.name
                )
                if target in pairs and pairs[target] != source:
                    raise ValueError("Conflicting source mapping")
                pairs[target] = source
    missing = [str(s) for s in pairs.values() if not s.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} required source files missing; first examples: {missing[:5]}"
        )
    existing = [str(t) for t in pairs if t.exists()]
    if existing:
        raise FileExistsError(f"Use a fresh staging root; targets already exist: {existing[:5]}")
    if not dry_run:
        for target, source in pairs.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    return len(pairs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pet-images", required=True, help="Official Oxford images/ folder")
    p.add_argument("--trimaps", required=True, help="Official annotations/trimaps/ folder")
    p.add_argument(
        "--dtd-images", required=True, help="DTD images/ folder containing texture-class folders"
    )
    p.add_argument("--output", required=True, help="DATA_ROOT to populate")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    count = stage(a.pet_images, a.trimaps, a.dtd_images, a.output, a.dry_run)
    print(f"{count} file destinations " + ("checked; no files copied" if a.dry_run else "copied"))


if __name__ == "__main__":
    main()
