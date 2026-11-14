"""Build our image set: CelebA-HQ at 256×256 + an index with the CelebA identity of every image.

Inputs (see README → Setup step 4; run scripts/setup_dfrap.sh first to extract the zip):
  data/CelebAMask-HQ/CelebA-HQ-img/{0..29999}.jpg             1024×1024 CelebA-HQ images
  data/CelebAMask-HQ/CelebA-HQ-to-CelebA-mapping.txt         columns: idx  orig_idx  orig_file
  data/celeba/Anno/identity_CelebA.txt                       "<celeba file> <identity>"

Outputs:
  data/celebahq_256/{hq_idx:05d}.png   RGB, 8-bit PNG, LANCZOS downscale 1024 → 256 (existing files are skipped)
  data/celebahq_256/_index.csv          hq_idx, celeba_file, identity   (identity → identity-disjoint splits)

No filtering against ComGAN's training set: it is CelebA-HQ itself (PROJECT.md §4.2), so all 30k images are kept.

Usage (dfrap env):
  python scripts/prepare_celebahq.py               # ~a few minutes the first time, safe to re-run
"""
import argparse
import csv
import os
from multiprocessing import Pool
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SIZE = 256


def read_mapping(path):
    """CelebA-HQ index → CelebA file number (int)."""
    rows = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 3 and parts[0].isdigit():          # skips the header line
                rows[int(parts[0])] = int(Path(parts[2]).stem)
    return rows


def read_identities(path):
    """CelebA file number (int) → identity (int)."""
    with open(path) as f:
        return {int(Path(name).stem): int(ident) for name, ident in (line.split() for line in f if line.strip())}


def resize_one(job):
    src, dst = job
    if not dst.exists():
        Image.open(src).convert("RGB").resize((SIZE, SIZE), Image.LANCZOS).save(dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hq-dir", type=Path, default=DATA / "CelebAMask-HQ")
    ap.add_argument("--identity", type=Path, default=DATA / "celeba" / "Anno" / "identity_CelebA.txt")
    ap.add_argument("--out", type=Path, default=DATA / "celebahq_256")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()

    mapping = read_mapping(args.hq_dir / "CelebA-HQ-to-CelebA-mapping.txt")
    identity = read_identities(args.identity)
    rows = [(i, f"{c:06d}.jpg", identity[c]) for i, c in sorted(mapping.items())]
    print(f"CelebA-HQ: {len(rows)} images, {len({r[2] for r in rows})} identities")

    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(args.hq_dir / "CelebA-HQ-img" / f"{i}.jpg", args.out / f"{i:05d}.png") for i, *_ in rows]
    missing = [src for src, _ in jobs if not src.exists()]
    assert not missing, f"{len(missing)} CelebA-HQ images missing, e.g. {missing[0]}"
    with Pool(args.workers) as pool:
        for k, _ in enumerate(pool.imap_unordered(resize_one, jobs, chunksize=64), 1):
            if k % 2000 == 0 or k == len(jobs):
                print(f"  resized {k}/{len(jobs)}", flush=True)

    with open(args.out / "_index.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["hq_idx", "celeba_file", "identity"])
        w.writerows(rows)
    print(f"→ {args.out}/ ({len(rows)} PNGs + _index.csv)")


if __name__ == "__main__":
    main()
