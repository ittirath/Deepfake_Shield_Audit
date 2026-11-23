"""RQ1 heavy loops (PROJECT.md §4.5 step 1–2): shields once per source, then the JPEG sweep on every pair.

Both loops write to disk as they go and skip finished work, so an interrupted run (kernel restart, OOM kill) resumes
where it stopped. Nothing large is kept in memory: shields live as 8-bit PNGs, swaps are scored and dropped.

    rq1.generate_shields(source_hqs, simG, ComG, ComG_woj, shield_dir)       # {shield}/{hq:05d}.png
    rq1.run_swaps(pair_table, judges, simG, shield_dir, out_csv, qualities)   # one CSV row per (pair, shield, q)

Conditions (PROJECT.md §4.6): "clean" = x (C0 at q = none, C1 below), a shield = x+δ (C2 at q = none, C3 below).
The JPEG is applied to the source only; the target stays clean.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

import compression
import dfrap_api as api
import metrics
import pairs
import shields

SHIELDS = ["PGD", "DF-RAP", "PGD-EOT"]
CONDITIONS = ["clean"] + SHIELDS          # what is fed to SimSwap, before JPEG


def quality_name(quality):
    return "none" if quality is None else str(quality)


def shield_path(shield_dir, shield, hq_idx):
    return Path(shield_dir) / shield / f"{int(hq_idx):05d}.png"


def load_condition(condition, hq_idx, shield_dir, device=api.DEVICE):
    """Source photo (clean) or its saved shield, as 1x3x256x256 in [-1, 1]."""
    path = pairs.image_path(hq_idx) if condition == "clean" else shield_path(shield_dir, condition, hq_idx)
    return compression.from_uint8(np.asarray(Image.open(path).convert("RGB")), device)


def load_target(target_hq):
    """Target in [0, 1] (SimSwap's convention): t_sh for target_hq = -1, else a CelebA-HQ image."""
    return api.load_target(api.T_SH if target_hq < 0 else pairs.image_path(target_hq))


def _eta(done, total, started):
    elapsed = time.time() - started
    remaining = elapsed / done * (total - done) if done else float("nan")
    return f"{done}/{total}, {elapsed / 60:.0f} min elapsed, ~{remaining / 60:.0f} min left"


def generate_shields(source_hqs, simG, ComG, ComG_woj, shield_dir, seed_base=0, report_every=10):
    """Compute the 3 shields of every source against t_sh and save them as 8-bit PNGs; existing files are skipped.
    Seed = seed_base + hq index (same seed for the three shields of one source: same random start)."""
    t_sh = api.load_target(api.T_SH)
    random_jpeg = shields.RandomDiffJPEG(api.DEVICE)
    for shield in SHIELDS:
        (Path(shield_dir) / shield).mkdir(parents=True, exist_ok=True)
    to_do = [hq for hq in source_hqs if not all(shield_path(shield_dir, s, hq).exists() for s in SHIELDS)]
    print(f"{len(source_hqs) - len(to_do)} sources already shielded, {len(to_do)} to do")
    started = time.time()
    for done, hq_idx in enumerate(to_do, start=1):
        source = pairs.load_image(hq_idx, api.DEVICE)
        seed = seed_base + int(hq_idx)
        makers = {"PGD": lambda: api.shield(source, t_sh, simG, ComG, ComG_woj, comgan=False, seed=seed),
                  "DF-RAP": lambda: api.shield(source, t_sh, simG, ComG, ComG_woj, comgan=True, seed=seed),
                  "PGD-EOT": lambda: shields.pgd_eot(source, t_sh, simG, seed=seed, rand_jpeg=random_jpeg)}
        for shield, make in makers.items():
            path = shield_path(shield_dir, shield, hq_idx)
            if not path.exists():
                Image.fromarray(compression.to_uint8(make())).save(path)
        if done % report_every == 0 or done == len(to_do):
            print(f"  shields: {_eta(done, len(to_do), started)}")


def shield_visibility(source_hqs, shield_dir, device=api.DEVICE):
    """PSNR, SSIM, LPIPS (AlexNet) and L∞ (/255) of x vs x+δ, per (source, shield), from the saved PNGs."""
    import lpips
    from skimage.metrics import structural_similarity
    lpips_net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    rows = []
    for hq_idx in source_hqs:
        source = load_condition("clean", hq_idx, shield_dir, device)
        for shield in SHIELDS:
            shielded = load_condition(shield, hq_idx, shield_dir, device)
            with torch.no_grad():
                perceptual = lpips_net(source, shielded).item()     # LPIPS takes [-1, 1]
            rows.append(dict(source_hq=hq_idx, shield=shield, psnr=metrics.psnr(source, shielded),
                             ssim=structural_similarity(compression.to_uint8(source), compression.to_uint8(shielded),
                                                        channel_axis=2, data_range=255),
                             lpips=perceptual, linf_255=(shielded - source).abs().max().item() * 127.5))
    return pd.DataFrame(rows)


def swap_conditions(hq_idx, target, simG, shield_dir, qualities, batch_size=16):
    """Swaps of every (condition, quality) of one source onto one target → 1 tensor, rows ordered condition-major
    (row = condition_index * len(qualities) + quality_index; rows 0..len(qualities)-1 are the clean swaps)."""
    inputs = torch.cat([compression.jpeg(load_condition(condition, hq_idx, shield_dir), quality)
                        for condition in CONDITIONS for quality in qualities])
    return torch.cat([api.swap(inputs[start:start + batch_size],
                               target.expand(len(inputs[start:start + batch_size]), -1, -1, -1), simG)
                      for start in range(0, len(inputs), batch_size)])


def run_swaps(pair_table, judges, simG, shield_dir, out_csv, qualities, batch_size=16, report_every=10):
    """Swap every pair under every (condition, quality), score it with every judge, append rows to `out_csv`
    after each source. Sources already in `out_csv` are skipped. Columns per judge J:
      s_to_source_J      cos(J(swap), J(clean source x))           M1: s_cl for clean, s_sh for a shield
      s_to_clean_swap_J  cos(J(swap), J(clean swap at the same q))  M2
      target_to_tsh_J    cos(J(target), J(t_sh))                    RQ1b: how close the target is to the shield target
      target_to_source_J cos(J(target), J(x))                       how much the target already looks like the source
    and l1 = mean |swap − clean swap at the same q| (prior-work metric, on [-1, 1])."""
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    done_sources = set(pd.read_csv(out_csv, usecols=["source_hq"]).source_hq) if out_csv.exists() else set()
    to_do = [hq for hq in pair_table.source_hq.unique() if hq not in done_sources]
    print(f"{len(done_sources)} sources already scored, {len(to_do)} to do")
    quality_names = [quality_name(quality) for quality in qualities]
    to_judge_range = lambda target: target * 2 - 1            # targets are [0, 1], judges take [-1, 1]
    t_sh_embedding = {judge: embed(to_judge_range(api.load_target(api.T_SH))) for judge, embed in judges.items()}
    started = time.time()
    for done, hq_idx in enumerate(to_do, start=1):
        source_embedding = {judge: embed(load_condition("clean", hq_idx, shield_dir)) for judge, embed in judges.items()}
        rows = []
        for pair in pair_table[pair_table.source_hq == hq_idx].itertuples():
            target = load_target(pair.target_hq)
            target_embedding = {judge: embed(to_judge_range(target)) for judge, embed in judges.items()}
            swaps = swap_conditions(hq_idx, target, simG, shield_dir, qualities, batch_size)
            swap_embedding = {judge: embed(swaps) for judge, embed in judges.items()}
            n_qualities = len(qualities)
            for condition_index, condition in enumerate(CONDITIONS):
                for quality_index, name in enumerate(quality_names):
                    row_index, clean_index = condition_index * n_qualities + quality_index, quality_index
                    row = dict(source_hq=hq_idx, source_identity=pair.source_identity, target=pair.target,
                               target_identity=pair.target_identity, seen=pair.seen, match_level=pair.match_level,
                               shield=condition, quality=name)
                    for judge in judges:
                        embedding = swap_embedding[judge]
                        row[f"s_to_source_{judge}"] = metrics.cos(embedding[row_index:row_index + 1],
                                                                  source_embedding[judge])
                        row[f"s_to_clean_swap_{judge}"] = metrics.cos(embedding[row_index:row_index + 1],
                                                                      embedding[clean_index:clean_index + 1])
                        row[f"target_to_tsh_{judge}"] = metrics.cos(target_embedding[judge], t_sh_embedding[judge])
                        row[f"target_to_source_{judge}"] = metrics.cos(target_embedding[judge], source_embedding[judge])
                    row["l1"] = (swaps[row_index] - swaps[clean_index]).abs().mean().item()
                    rows.append(row)
            del swaps, swap_embedding
        pd.DataFrame(rows).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
        if done % report_every == 0 or done == len(to_do):
            print(f"  swaps: {_eta(done, len(to_do), started)}")


def swaps_for_display(hq_idx, target_hq, simG, shield_dir, qualities):
    """{(condition, quality name): HxWx3 uint8 swap} for one (source, target), recomputed (swaps are never stored)."""
    swaps = swap_conditions(hq_idx, load_target(target_hq), simG, shield_dir, qualities)
    keys = [(condition, quality_name(quality)) for condition in CONDITIONS for quality in qualities]
    return {key: compression.to_uint8(swaps[index:index + 1]) for index, key in enumerate(keys)}
