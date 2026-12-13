"""RQ2 configuration, fixed once *before* the long runs (same rule as RQ1's configs, PROJECT.md §8.6).

Written by notebook 04 §2 (first run), read everywhere else — notebooks 04–05 and the Slurm scripts:

    configs/rq2.json              N, seeds, JPEG qualities, p_clean, validation set, training hyper-parameters
    configs/rq2_train_images.csv  the training photos (train split only), one per identity first
    configs/rq2_val_pairs.csv     validation pairs (validation split only): t_sh + matched targets

    cfg = config.load()                       # raises if notebook 04 §2 has not been run yet
    config.qualities(cfg["qualities"])        # ["none", 95, …] (JSON) → [None, 95, …] (code)
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"
RQ2_JSON = CONFIG_DIR / "rq2.json"
TRAIN_IMAGES_CSV = CONFIG_DIR / "rq2_train_images.csv"
VAL_PAIRS_CSV = CONFIG_DIR / "rq2_val_pairs.csv"
SHIELD_DIR = ROOT / "data" / "rq2" / "shields"            # gitignored (data/), same layout as RQ1's shields
PILOT_DIR = ROOT / "data" / "rq2" / "pilot_shields"       # 3 shields × a few photos, for notebook 04 §4 only
RUNS_DIR = ROOT / "runs" / "rq2"                          # one folder per training run (weights: never committed)

DEFAULT = dict(
    shield="DF-RAP",                                     # setup A: train on DF-RAP only
    n_train=5383,                                        # = one photo per training identity (notebook 04 §2)
    seed=0,
    qualities=["none", 95, 92, 90, 85, 80, 70, 50],      # = the RQ1 sweep; drawn uniformly per training sample
    p_clean=0.2,                                         # share of clean J_q(x) inputs (condition C6)
    n_val_sources=100, val_targets=1, val_qualities=[92, 85, 70],
    train=dict(base=64, levels=4, batch_size=16, lr=2e-4, epochs=30, num_workers=8, amp=False, log_every=50,
               weights=dict(l1=1.0, lpips=0.5, identity=0.25)),
)


def qualities(values):
    """JSON quality list → code list ("none" → None)."""
    return [None if v in ("none", None) else int(v) for v in values]


def load():
    if not RQ2_JSON.exists():
        raise FileNotFoundError(f"{RQ2_JSON} missing: run notebook 04 section 2 first (it fixes N and writes it)")
    return json.loads(RQ2_JSON.read_text())


def train_images():
    return pd.read_csv(TRAIN_IMAGES_CSV)


def val_pairs():
    return pd.read_csv(VAL_PAIRS_CSV)


def facenet_floor(tau):
    """FaceNet's matched-impostor floor s̄_imp from configs/tau.json (notebook 03 names the judges FN/ADA/AF)."""
    for key in ("FN", "facenet", "FaceNet"):
        if key in tau:
            return float(tau[key]["s_imp_matched"])
    raise KeyError(f"no FaceNet entry in tau.json (keys: {list(tau)})")
