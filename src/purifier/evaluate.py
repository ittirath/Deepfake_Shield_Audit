"""RQ2 test evaluation (PROJECT.md §4.6–4.7, conditions C4–C7): the RQ1 sweep again, with a purifier (or a cheap
baseline) between the JPEG and SimSwap. Run once, at the end, on the 500 TEST sources and the best checkpoint.

    attacker downloads J_q(source) ──► method(·) ──► 8-bit PNG ──► SimSwap(·, target) ──► FaceNet / AdaFace / ArcFace

`source` is the clean photo or one of RQ1's saved shields (data/rq1/shields/). `method` is one of:

    none        nothing (the RQ1 rows, recomputed here so this CSV is self-contained and the environment is checked)
    purifier    the trained U-Net (best.pt)
    gauss       Gaussian blur, radius 1          ┐
    median      3×3 median filter                ├ C5: cheap baselines, no training
    jpeg75      one more JPEG at quality 75      ┘

Which (source, method) combinations are run (METHODS below):

    clean   + none       C1   the attacker's ceiling (reference s_cl for PI′, and for M2)
    DF-RAP  + none       C3   = RQ1's result, the "before" of RQ2
    DF-RAP  + purifier   C4   main RQ2 result
    DF-RAP  + baselines  C5   is a learned purifier needed?
    clean   + purifier   C6   does the purifier harm unprotected photos?
    PGD     + purifier   C7   shields the purifier never saw in training
    PGD-EOT + purifier   C7

Output, one row per (pair, source, method, q), appended after every test source (resumable, like rq1.run_swaps):

    results/rq2/eval_scores.csv    s_to_source_{J}, s_to_clean_swap_{J} per judge J, l1  (same meaning as RQ1)
    results/rq2/eval_quality.csv   PSNR / SSIM / LPIPS of what is fed to SimSwap vs the clean original x

Sanity check: with an UNTRAINED purifier (exactly the identity, see model.py) every `purifier` row must equal the
matching `none` row, and the `none` rows must match RQ1's CSV (exactly on the same GPU/environment, to a few 1e-3
on another one). `check_against_rq1` prints both comparisons.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter

import compression
import dfrap_api as api
import metrics
import rq1
from purifier.model import as_purifier

ROOT = Path(__file__).resolve().parents[2]
RQ1_SHIELD_DIR = ROOT / "data" / "rq1" / "shields"            # written by notebook 03 (gitignored)
RQ1_SCORES = ROOT / "results" / "rq1" / "swap_scores.csv"
OUT_DIR = ROOT / "results" / "rq2"
JUDGE_NAMES = ["FN", "ADA", "AF"]

# (source condition, method), in the order rows are written. The first one must be the clean reference.
METHODS = [("clean", "none"), ("DF-RAP", "none"),
           ("DF-RAP", "purifier"), ("DF-RAP", "gauss"), ("DF-RAP", "median"), ("DF-RAP", "jpeg75"),
           ("clean", "purifier"), ("PGD", "purifier"), ("PGD-EOT", "purifier")]
CONDITION_ID = {"C1": ("clean", "none"), "C3": ("DF-RAP", "none"), "C4": ("DF-RAP", "purifier"),
                "C6": ("clean", "purifier"), "C7": ("PGD", "purifier")}   # for reading the results; C5/C7 have several


# ── The cheap baselines (C5). All work on 8-bit pixels, like an attacker editing the downloaded file ──────────────
def _pil_filter(x, image_filter):
    return compression.from_uint8(np.asarray(Image.fromarray(compression.to_uint8(x)).filter(image_filter)), x.device)


BASELINES = {
    "gauss": lambda x: _pil_filter(x, ImageFilter.GaussianBlur(radius=1)),
    "median": lambda x: _pil_filter(x, ImageFilter.MedianFilter(size=3)),
    "jpeg75": lambda x: compression.jpeg(x, 75),
}


def method_inputs(hq_idx, qualities, purify, shield_dir=RQ1_SHIELD_DIR):
    """What SimSwap is fed for one source: one 8-bit image per (method combination, q), stacked in METHODS-major
    order (row = method_index * len(qualities) + quality_index). Independent of the target, so computed once per
    source and reused for its 6 targets."""
    rows = []
    for condition, method in METHODS:
        source = rq1.load_condition(condition, hq_idx, shield_dir)
        for quality in qualities:
            downloaded = compression.jpeg(source, quality)              # what the attacker scrapes (8-bit already)
            if method == "none":
                fed = downloaded
            elif method == "purifier":
                fed = compression.png8(purify(downloaded))              # the attacker saves the purified image
            else:
                fed = BASELINES[method](downloaded)
            rows.append(fed)
    return torch.cat(rows)


def _image_quality(fed, clean, lpips_net):
    """PSNR, SSIM, LPIPS of every fed image vs the clean original (one row each)."""
    from skimage.metrics import structural_similarity
    clean_uint8 = compression.to_uint8(clean)
    with torch.no_grad():
        perceptual = lpips_net(fed, clean.expand_as(fed)).flatten().tolist()
    return [dict(psnr=metrics.psnr(fed[i:i + 1], clean),
                 ssim=structural_similarity(compression.to_uint8(fed[i:i + 1]), clean_uint8, channel_axis=2,
                                            data_range=255),
                 lpips=perceptual[i]) for i in range(len(fed))]


def run(pair_table, net, judges, simG, qualities, out_dir=OUT_DIR, shield_dir=RQ1_SHIELD_DIR, batch_size=16,
        report_every=10):
    """Score every (pair, method combination, q) and append to out_dir/eval_scores.csv + eval_quality.csv after
    each source. Sources already in eval_scores.csv are skipped, so a stopped job is simply resubmitted."""
    import lpips
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scores_csv, quality_csv = out_dir / "eval_scores.csv", out_dir / "eval_quality.csv"
    done = set(pd.read_csv(scores_csv, usecols=["source_hq"]).source_hq) if scores_csv.exists() else set()
    to_do = [hq for hq in pair_table.source_hq.unique() if hq not in done]
    print(f"{len(done)} sources already scored, {len(to_do)} to do", flush=True)

    purify = as_purifier(net, batch_size)
    lpips_net = lpips.LPIPS(net="alex", verbose=False).to(api.DEVICE).eval()
    names = [rq1.quality_name(q) for q in qualities]
    n_q = len(qualities)
    started = time.time()
    for count, hq_idx in enumerate(to_do, start=1):
        fed = method_inputs(hq_idx, qualities, purify, shield_dir)
        clean = rq1.load_condition("clean", hq_idx, shield_dir)
        source_embedding = {j: embed(clean) for j, embed in judges.items()}

        quality_rows = []
        for (condition, method), start in zip(METHODS, range(0, len(fed), n_q)):
            for name, row in zip(names, _image_quality(fed[start:start + n_q], clean, lpips_net)):
                quality_rows.append(dict(source_hq=hq_idx, shield=condition, method=method, quality=name, **row))

        score_rows = []
        for pair in pair_table[pair_table.source_hq == hq_idx].itertuples():
            target = rq1.load_target(pair.target_hq)
            swaps = torch.cat([api.swap(fed[i:i + batch_size], target.expand(len(fed[i:i + batch_size]), -1, -1, -1),
                                        simG) for i in range(0, len(fed), batch_size)])
            swap_embedding = {j: embed(swaps) for j, embed in judges.items()}
            for m, (condition, method) in enumerate(METHODS):
                for k, name in enumerate(names):
                    r, ref = m * n_q + k, k                          # ref = clean + none at the same q (row block 0)
                    row = dict(source_hq=hq_idx, source_identity=pair.source_identity, target=pair.target,
                               target_identity=pair.target_identity, seen=pair.seen, match_level=pair.match_level,
                               shield=condition, method=method, quality=name)
                    for j in judges:
                        e = swap_embedding[j]
                        row[f"s_to_source_{j}"] = metrics.cos(e[r:r + 1], source_embedding[j])
                        row[f"s_to_clean_swap_{j}"] = metrics.cos(e[r:r + 1], e[ref:ref + 1])
                    row["l1"] = (swaps[r] - swaps[ref]).abs().mean().item()
                    score_rows.append(row)
            del swaps, swap_embedding

        # quality first: if the job dies between the two writes, the source is redone (scores decide what is done)
        pd.DataFrame(quality_rows).to_csv(quality_csv, mode="a", header=not quality_csv.exists(), index=False)
        pd.DataFrame(score_rows).to_csv(scores_csv, mode="a", header=not scores_csv.exists(), index=False)
        if count % report_every == 0 or count == len(to_do):
            print(f"  eval: {rq1._eta(count, len(to_do), started)}", flush=True)


# ── Reading the results ───────────────────────────────────────────────────────────────────────────────────────────
def load_scores(scores_csv=OUT_DIR / "eval_scores.csv", quality_order=None):
    """eval_scores.csv → long table (one row per pair × combination × q × judge), with `shield` relabelled so that
    RQ1's metric helpers work unchanged: "clean" = the reference (clean + none), every other combination becomes
    e.g. "DF-RAP" (C3), "DF-RAP + purifier" (C4), "clean + purifier" (C6)."""
    results = pd.read_csv(scores_csv, dtype={"quality": str, "target": str})
    results = results.drop_duplicates(["source_hq", "target", "shield", "method", "quality"])
    label = np.where(results.method == "none", results.shield, results.shield + " + " + results.method)
    results["shield"] = label
    results["target_set"] = np.where(results.seen, "seen (t_sh)", "unseen (matched)")
    if quality_order is not None:
        results["quality"] = pd.Categorical(results.quality, categories=quality_order, ordered=True)
    return metrics.long_scores(results.drop(columns=["method"]), JUDGE_NAMES)


def summary(scores, tau_json=ROOT / "configs" / "tau.json", cells=("target_set", "quality", "judge")):
    """PI′ and success rate (with 95 % CIs over sources) for every combination vs the clean reference.
    Reading: "DF-RAP" = C3 (before), "DF-RAP + purifier" = C4 (after): the purifier works if PI′ drops towards 0.
    "clean + purifier" (C6): PI′ ≈ 0 means the purifier does not harm unprotected swaps (> 0 = it does)."""
    tau = json.loads(Path(tau_json).read_text())
    floor = {j: tau[j]["s_imp_matched"] for j in JUDGE_NAMES}
    thresholds = {j: tau[j]["tau_matched"] for j in JUDGE_NAMES}
    return (metrics.protection_table(scores, floor, cells=cells),
            metrics.rate_table(scores, thresholds, cells=cells))


def check_against_rq1(scores_csv=OUT_DIR / "eval_scores.csv", rq1_csv=RQ1_SCORES):
    """(1) `none` rows vs RQ1 (same pair, source, q): tells whether this environment reproduces RQ1.
    (2) `purifier` vs `none` rows: with an UNTRAINED purifier they must be identical (wiring check)."""
    ours = pd.read_csv(scores_csv, dtype={"quality": str, "target": str})
    old = pd.read_csv(rq1_csv, dtype={"quality": str, "target": str})
    keys = ["source_hq", "target", "shield", "quality"]
    cols = [f"s_to_source_{j}" for j in JUDGE_NAMES]
    merged = ours[ours.method == "none"].merge(old, on=keys, suffixes=("", "_rq1"))
    print(f"(1) none vs RQ1, {len(merged)} matching rows — max |difference| per judge "
          "(0 = identical; < ~0.01 = fine on another GPU):")
    for c in cols:
        print(f"      {c:16s} {np.abs(merged[c] - merged[c + '_rq1']).max():.2e}")
    pur = ours[ours.method == "purifier"].merge(ours[ours.method == "none"], on=keys, suffixes=("", "_none"))
    print(f"(2) purifier vs none, {len(pur)} matching rows — max |difference| per judge "
          "(must be 0 for an untrained purifier; large for a trained one):")
    for c in cols:
        print(f"      {c:16s} {np.abs(pur[c] - pur[c + '_none']).max():.2e}")
