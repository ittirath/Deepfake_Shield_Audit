"""Images, training shields and the on-the-fly JPEG dataset of the purifier (PROJECT.md §4.7, setup A).

Threat model: the attacker shields photos of *other* people (training identities) to get (shielded, clean) pairs;
the victim's clean photo is never available. Hence: training photos from the train split only, checkpoint selection
on the validation split, test split untouched until notebook 06.

    train_images = data.spread_sample(data.split_images(images, splits, "train"), n=5383, seed=0)
    val_pairs = data.validation_pairs(images, splits, n_sources=100, n_targets=1, seed=0)
    data.generate_shields(train_images.hq_idx, simG, ComG, ComG_woj, SHIELD_DIR, shields=["DF-RAP"])
    dataset = data.PurifierDataset(train_images.hq_idx, SHIELD_DIR, shields=["DF-RAP"], p_clean=0.2)

Shields are stored exactly like RQ1's (`{shield_dir}/{shield}/{hq:05d}.png`, seed = seed_base + hq index), so
`rq1.shield_path` / `rq1.load_condition` work on them.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

import compression
import dfrap_api as api
import pairs
import rq1
import shields as shield_module

ROOT = Path(__file__).resolve().parents[2]
QUALITIES = [None, 95, 92, 90, 85, 80, 70, 50]       # = the RQ1 sweep (configs/rq1.json); None = PNG round-trip


def split_images(images, splits, split):
    """Photos (hq_idx, identity, group, …) of the identities in one split."""
    return pairs.with_split(images, splits).query("split == @split").reset_index(drop=True)


def spread_sample(photos, n=None, seed=0):
    """`n` photos spread over identities: first one photo of every identity (random order), then a second one of
    every identity that has one, etc. → maximum identity diversity for any n. n=None: all photos, same order."""
    shuffled = photos.sample(frac=1, random_state=np.random.RandomState(seed)).copy()
    shuffled["rank_in_identity"] = shuffled.groupby("identity").cumcount()
    ordered = shuffled.sort_values("rank_in_identity", kind="mergesort")
    return (ordered if n is None else ordered.head(n)).drop(columns="rank_in_identity").reset_index(drop=True)


def validation_pairs(images, splits, n_sources=100, n_targets=1, seed=0):
    """(source, target) pairs inside the validation split, built with RQ1's own pairs.py: t_sh + `n_targets`
    demographically matched targets of other validation identities. pairs.py draws from the split named 'test',
    so the validation split is relabelled for the call (the real test split is renamed and never used)."""
    relabelled = splits.assign(split=splits.split.map({"validation": "test", "test": "held-out test"})
                               .fillna(splits.split))
    sources = pairs.choose_sources(images, relabelled, seed=seed)
    sources = sources.sample(n=min(n_sources, len(sources)), random_state=np.random.RandomState(seed))
    sources = sources.sort_values("source_hq").reset_index(drop=True)
    table = pairs.make_pairs(sources, images, relabelled, n_targets=n_targets, seed=seed)
    split_of = splits.set_index("identity").split
    assert split_of[table.source_identity].eq("validation").all()
    assert split_of[table.target_identity[table.target_identity >= 0]].eq("validation").all()
    return table


def generate_shields(source_hqs, simG, ComG, ComG_woj, shield_dir, shields=("DF-RAP",), seed_base=0, report_every=50):
    """Like rq1.generate_shields, but only the shields asked for (setup A trains on DF-RAP only, so computing PGD
    and PGD-EOT for 5k+ training photos would waste hours). Same file layout and seeds; existing files skipped."""
    t_sh = api.load_target(api.T_SH)
    random_jpeg = shield_module.RandomDiffJPEG(api.DEVICE) if "PGD-EOT" in shields else None
    for shield in shields:
        (Path(shield_dir) / shield).mkdir(parents=True, exist_ok=True)
    source_hqs = [int(hq) for hq in source_hqs]
    to_do = [hq for hq in source_hqs if not all(rq1.shield_path(shield_dir, s, hq).exists() for s in shields)]
    print(f"{len(source_hqs) - len(to_do)} sources already shielded, {len(to_do)} to do ({', '.join(shields)})")
    started = time.time()
    for done, hq_idx in enumerate(to_do, start=1):
        source = pairs.load_image(hq_idx, api.DEVICE)
        seed = seed_base + hq_idx
        makers = {"PGD": lambda: api.shield(source, t_sh, simG, ComG, ComG_woj, comgan=False, seed=seed),
                  "DF-RAP": lambda: api.shield(source, t_sh, simG, ComG, ComG_woj, comgan=True, seed=seed),
                  "PGD-EOT": lambda: shield_module.pgd_eot(source, t_sh, simG, seed=seed, rand_jpeg=random_jpeg)}
        for shield in shields:
            path = rq1.shield_path(shield_dir, shield, hq_idx)
            if not path.exists():
                Image.fromarray(compression.to_uint8(makers[shield]())).save(path)
        if done % report_every == 0 or done == len(to_do):
            print(f"  shields: {rq1._eta(done, len(to_do), started)}")


def time_shields(source_hqs, simG, ComG, ComG_woj, shields=("DF-RAP",)):
    """Seconds per shield on this machine (nothing saved): run on ~20 photos before launching thousands."""
    t_sh = api.load_target(api.T_SH)
    random_jpeg = shield_module.RandomDiffJPEG(api.DEVICE) if "PGD-EOT" in shields else None
    timings = {}
    for shield in shields:
        started = time.time()
        for hq in source_hqs:
            source = pairs.load_image(hq, api.DEVICE)
            if shield == "PGD-EOT":
                shield_module.pgd_eot(source, t_sh, simG, seed=int(hq), rand_jpeg=random_jpeg)
            else:
                api.shield(source, t_sh, simG, ComG, ComG_woj, comgan=(shield == "DF-RAP"), seed=int(hq))
        timings[shield] = (time.time() - started) / len(source_hqs)
    return pd.Series(timings, name="seconds per shield")


def _load_uint8(path):
    return np.asarray(Image.open(path).convert("RGB"))


class PurifierDataset(torch.utils.data.Dataset):
    """Item = (x̃, x, q, is_clean): x̃ = J_q(x + δ) or, with probability `p_clean`, J_q(x) (the purifier must leave
    unprotected photos alone, C6); x = the clean photo. q drawn uniformly from `qualities` at every access, so every
    epoch sees a new compression (Pillow, CPU, no gradient needed). Tensors 3x256x256 in [-1, 1]; q = -1 for none."""

    def __init__(self, hq_indices, shield_dir, shields=("DF-RAP",), qualities=QUALITIES, p_clean=0.2):
        self.hq_indices = [int(hq) for hq in hq_indices]
        self.shield_dir, self.shields, self.qualities, self.p_clean = shield_dir, list(shields), list(qualities), p_clean
        missing = [hq for hq in self.hq_indices[:50] for s in self.shields if not rq1.shield_path(shield_dir, s, hq).exists()]
        if missing:
            raise FileNotFoundError(f"shields missing for e.g. hq {missing[:5]}: run data.generate_shields first")

    def __len__(self):
        return len(self.hq_indices)

    def __getitem__(self, index):
        hq = self.hq_indices[index]
        clean = compression.from_uint8(_load_uint8(pairs.image_path(hq)))
        is_clean = np.random.rand() < self.p_clean
        if is_clean:
            source = clean
        else:
            shield = self.shields[np.random.randint(len(self.shields))]
            source = compression.from_uint8(_load_uint8(rq1.shield_path(self.shield_dir, shield, hq)))
        quality = self.qualities[np.random.randint(len(self.qualities))]
        return compression.jpeg(source, quality)[0], clean[0], -1 if quality is None else int(quality), bool(is_clean)


def worker_init(worker_id):
    """DataLoader workers: different numpy seed per worker and epoch (else every worker draws the same q)."""
    np.random.seed(torch.initial_seed() % 2 ** 32)
