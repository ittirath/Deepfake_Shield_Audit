"""Build our image set: CelebA-HQ at 256×256 + an index with identities and overlap with ComGAN's training set.

Inputs (see README → Setup step 4; run scripts/setup_dfrap.sh first to extract the zip):
  data/CelebAMask-HQ/CelebA-HQ-img/{0..29999}.jpg             1024×1024 CelebA-HQ images
  data/CelebAMask-HQ/CelebA-HQ-to-CelebA-mapping.txt         columns: idx  orig_idx  orig_file
  data/celeba/Anno/identity_CelebA.txt                       "<celeba file> <identity>"
  DF_RAP/data/OSN-transmission_mini_CelebA/original_images/  ComGAN's training images (file names only)

Outputs:
  data/celebahq_256/{hq_idx:05d}.png   RGB, 8-bit PNG, LANCZOS downscale 1024 → 256 (existing files are skipped)
  data/celebahq_256/_index.csv          hq_idx, celeba_file, identity, in_osn

Usage (dfrap env):
  python scripts/prepare_celebahq.py               # resize + index (~a few minutes)
  python scripts/prepare_celebahq.py --index-only  # only print the overlap summary, write nothing
"""
import argparse
import csv
import os
from multiprocessing import Pool
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OSN = ROOT / "DF_RAP" / "data" / "OSN-transmission_mini_CelebA" / "original_images"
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
    ap.add_argument("--osn-dir", type=Path, default=OSN)
    ap.add_argument("--out", type=Path, default=DATA / "celebahq_256")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--index-only", action="store_true", help="print the overlap summary only, write nothing")
    args = ap.parse_args()

    mapping = read_mapping(args.hq_dir / "CelebA-HQ-to-CelebA-mapping.txt")
    identity = read_identities(args.identity)
    osn = {int(p.stem) for p in args.osn_dir.glob("*.png")}
    assert osn, f"no OSN originals found in {args.osn_dir} (run scripts/setup_dfrap.sh)"

    rows = [(i, f"{c:06d}.jpg", identity[c], int(c in osn)) for i, c in sorted(mapping.items())]

    n, n_osn = len(rows), sum(r[3] for r in rows)
    ids_all = {r[2] for r in rows}
    ids_free = {r[2] for r in rows if not r[3]}
    print(f"CelebA-HQ images:              {n}")
    print(f"  in ComGAN's training set:    {n_osn} ({100 * n_osn / n:.1f} %)   [OSN set: {len(osn)} images]")
    print(f"  not in it (usable for test): {n - n_osn}")
    print(f"identities:                    {len(ids_all)}  (with >= 1 usable image: {len(ids_free)})")
    if args.index_only:
        return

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
        w.writerow(["hq_idx", "celeba_file", "identity", "in_osn"])
        w.writerows(rows)
    print(f"→ {args.out}/ ({n} PNGs + _index.csv)")


if __name__ == "__main__":
    main()
