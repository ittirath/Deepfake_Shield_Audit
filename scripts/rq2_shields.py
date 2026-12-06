"""RQ2 phase 3, step 1: DF-RAP shields of the purifier's training and validation photos (PROJECT.md §4.7, setup A).

Long (thousands of PGD runs through ComGAN + SimSwap) → run as a Slurm job (slurm/rq2_shields.sbatch), not in a
notebook. Resumable: existing PNGs are skipped, so a killed or timed-out job is simply resubmitted.
Reads the write-once configs of notebook 04 §2 (configs/rq2.json, rq2_train_images.csv, rq2_val_pairs.csv).

    python scripts/rq2_shields.py --part val      # 100 validation sources first (needed by training's validation)
    python scripts/rq2_shields.py --part train    # the N training photos
    python scripts/rq2_shields.py                 # both, validation first
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import dfrap_api as api                       # noqa: E402
from purifier import config, data             # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", choices=["val", "train", "all"], default="all")
    args = parser.parse_args()

    cfg = config.load()
    print(f"device {api.DEVICE}; shield {cfg['shield']}; output {config.SHIELD_DIR}", flush=True)
    simG = api.load_simswap()
    ComG, ComG_woj = api.load_comgan()
    if args.part in ("val", "all"):
        val_sources = sorted(config.val_pairs().source_hq.unique())
        print(f"validation: {len(val_sources)} sources", flush=True)
        data.generate_shields(val_sources, simG, ComG, ComG_woj, config.SHIELD_DIR, shields=[cfg["shield"]])
    if args.part in ("train", "all"):
        train_hqs = config.train_images().hq_idx.tolist()
        print(f"train: {len(train_hqs)} photos", flush=True)
        data.generate_shields(train_hqs, simG, ComG, ComG_woj, config.SHIELD_DIR, shields=[cfg["shield"]])
    print("done", flush=True)


if __name__ == "__main__":
    main()
