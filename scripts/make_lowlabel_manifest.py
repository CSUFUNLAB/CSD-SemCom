"""Recreate the class-independent low-label training assignment."""

from pathlib import Path
import argparse, gzip, hashlib, json


def digest(s):
    return hashlib.sha256(s.encode()).digest()


def read(path):
    p = Path(path)
    b = p.read_bytes()
    return json.loads(gzip.decompress(b) if p.suffix == ".gz" else b)


def sanitize(records, seed, pool):
    labeled = set(
        sorted(range(len(records)), key=lambda i: digest(f"lowlabel-v2:labels:{seed}:{i}"))[:735]
    )
    result = []
    for i, r in enumerate(records):
        # No class, alignment, species or original counterfactual is read here.
        candidates = [p for p in pool if p != r["background"]]
        donor = candidates[
            int.from_bytes(digest(f"lowlabel-v2:donor:20261028:{i}")[:8], "big") % len(candidates)
        ]
        available = i in labeled
        out = {k: r[k] for k in ["pet_image", "trimap", "background"]}
        out.update(
            source_id=f"opaque_train_{i:05d}",
            background_cf=donor,
            y=int(r["y"]) if available else -100,
            style=int(r["style"]) if available else -100,
            # Training never uses edited style; preserve no hidden category metadata.
            style_cf=-100,
            label_available=available,
        )
        result.append(out)
    return result, sorted(labeled)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-manifest", required=True)
    p.add_argument("--donor-pool", required=True)
    p.add_argument("--datasets", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()

    def rebase(v):
        if isinstance(v, dict):
            return {k: rebase(x) for k, x in v.items()}
        if isinstance(v, list):
            return [rebase(x) for x in v]
        return (
            v.replace("${DATA_ROOT}", str(Path(a.datasets).resolve())) if isinstance(v, str) else v
        )

    source = rebase(read(a.source_manifest))
    pool = rebase(read(a.donor_pool))["paths"]
    assert len(source["records"]) == 2938 and len(pool) == len(set(pool))
    records, _ = sanitize(source["records"], a.seed, pool)
    with Path(a.output).open("x") as f:
        json.dump(
            {
                "artifact_type": "oxford_pets_dtd_pair_manifest_v1",
                "split": "train",
                "records": records,
            },
            f,
            indent=2,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
