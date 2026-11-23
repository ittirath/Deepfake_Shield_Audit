"""Identity judges and image metrics (PROJECT.md §4.4). Images are 1x3xHxW (or Nx3xHxW) tensors in [-1, 1].

    fn = facenet_embedder(device)     # main judge: FaceNet (InceptionResnetV1, VGGFace2), independent of the shield
    ada = adaface_embedder(device)    # second independent judge: AdaFace IR-101 (WebFace12M)
    af = arcface_embedder(simG)       # optimistic judge: SimSwap's own ArcFace, the network the shield attacks
    cos(fn(a), fn(b))                 # identity similarity in [-1, 1]
    psnr(a, b)                        # dB, on the [0, 1] scale

Aggregates over the per-pair score table of an experiment (rq1.run_swaps), with 95 % CIs from a **source-level**
bootstrap: the pairs of one source share the same shield δ, so they are not independent; whole sources are resampled.

    scores = long_scores(results, judges)                         # one row per (pair, shield, q, judge)
    protection_table(scores, impostor_floor, cells)               # PI′ (or old PI with floor 0) + CI
    rate_table(scores, tau, cells)                                # success rate (s_sh < τ) and clean pass rate + CI
    breaking_points(pi_table, threshold=0.1)                      # mildest q with PI′ < threshold
LPIPS / SSIM of shields: rq1.shield_visibility.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
ADAFACE_DIR = ROOT / "external" / "AdaFace"   # upstream repo at a pinned commit (scripts/setup_dfrap.sh), never edited
ADAFACE_CKPT = ADAFACE_DIR / "pretrained" / "adaface_ir101_webface12m.ckpt"   # Lightning checkpoint, 1.5 GB


def facenet_embedder(device):
    """FaceNet (facenet-pytorch==2.5.3, VGGFace2 weights, downloaded to ~/.cache/torch on first use).
    Returns emb(x) → N×512, L2-normalised."""
    from facenet_pytorch import InceptionResnetV1
    net = InceptionResnetV1(pretrained="vggface2").eval().to(device)

    @torch.no_grad()
    def emb(x):
        # Our [-1, 1] is (p - 127.5) / 127.5; facenet-pytorch's standardisation is (p - 127.5) / 128.
        x = F.interpolate(x, size=(160, 160), mode="bilinear", align_corners=False)
        return net(x * (127.5 / 128))
    return emb


def adaface_embedder(device, ckpt=ADAFACE_CKPT, crop=None):
    """AdaFace IR-101 (WebFace12M), from the AdaFace repo's own `net.py`. Input: our [-1, 1] RGB image, which is
    already AdaFace's normalisation ((p/255 - 0.5) / 0.5); it expects **BGR** at 112 px, so channels are flipped.
    `crop` (fraction of the side, centred) optionally tightens our loose CelebA-HQ crop before resizing.
    Returns emb(x) → N×512, L2-normalised. The backbone is cached next to the checkpoint on first use
    (`*_backbone.pt`, ~250 MB), so the 1.5 GB checkpoint (mostly the training head) is only read once."""
    spec = importlib.util.spec_from_file_location("adaface_net", ADAFACE_DIR / "net.py")   # not `net`: DF_RAP has one
    adaface_net = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adaface_net)
    net = adaface_net.build_model("ir_101")
    cache = ckpt.with_name(ckpt.stem + "_backbone.pt")
    if not cache.exists():
        full = torch.load(str(ckpt), map_location="cpu")["state_dict"]
        torch.save({key[len("model."):]: val for key, val in full.items() if key.startswith("model.")}, str(cache))
        del full
    net.load_state_dict(torch.load(str(cache), map_location="cpu"))
    net = net.eval().to(device)

    @torch.no_grad()
    def emb(x):
        if crop is not None:
            side = x.shape[-1]
            margin = round(side * (1 - crop) / 2)
            x = x[..., margin:side - margin, margin:side - margin]
        x = F.interpolate(x, size=(112, 112), mode="bilinear", align_corners=False)
        return net(x.flip(1))[0]   # RGB → BGR; net returns (normalised embedding, norm)
    return emb


def arcface_embedder(simG):
    """SimSwap's ArcFace, scored as in DF_RAP's demo (and dfrap_api.arcface_sim): [0, 1] input at 112 px.
    Returns emb(x) → N×512 (not normalised; cos() takes care of it)."""
    @torch.no_grad()
    def emb(x):
        return simG.netArc(F.interpolate(((x + 1) / 2).clamp(0, 1), size=(112, 112)))
    return emb


def cos(e1, e2):
    """Cosine similarity of two embeddings (batch of 1 → float, else tensor of N values)."""
    s = F.cosine_similarity(e1, e2)
    return s.item() if s.numel() == 1 else s


def psnr(a, b):
    """PSNR in dB between two [-1, 1] images, computed on the [0, 1] scale."""
    mse = F.mse_loss((a + 1) / 2, (b + 1) / 2).item()
    return float("inf") if mse == 0 else 10 * torch.log10(torch.tensor(1 / mse)).item()


def protection_index(clean_mean, shield_mean, impostor_floor=0.0):
    """PI′ = (s̄_cl − s̄_sh) / (s̄_cl − s̄_imp): share of the achievable identity transfer removed by the shield.
    ≈ 1: the swap looks like a (similar) stranger; ≈ 0: shield broken. impostor_floor = 0 gives the old PI."""
    return (clean_mean - shield_mean) / (clean_mean - impostor_floor)


def long_scores(results, judges):
    """Per-pair score table with one column per judge → one row per judge (`judge`, `s_to_source`,
    `s_to_clean_swap`, `target_to_tsh`, `target_to_source`)."""
    parts = []
    for judge in judges:
        part = results.drop(columns=[c for c in results.columns if c.endswith(tuple(f"_{j}" for j in judges))])
        for measure in ["s_to_source", "s_to_clean_swap", "target_to_tsh", "target_to_source"]:
            if f"{measure}_{judge}" in results:
                part[measure] = results[f"{measure}_{judge}"].values
        parts.append(part.assign(judge=judge))
    return pd.concat(parts, ignore_index=True)


def bootstrap_cell_means(table, value, cells, source="source_hq", n_resamples=1000, seed=0):
    """Mean of `value` per cell (groups of `cells`), and the same means over `n_resamples` bootstrap resamples of
    whole sources. Returns (point: Series indexed by cell, resampled: DataFrame n_resamples × cells).
    Every cell uses the same resampled sources, so statistics combining cells (e.g. PI′) stay paired."""
    sums = table.pivot_table(index=source, columns=cells, values=value, aggfunc="sum", fill_value=0.0, observed=True)
    counts = table.pivot_table(index=source, columns=cells, values=value, aggfunc="count", fill_value=0, observed=True)
    counts = counts.reindex_like(sums).fillna(0)
    n_sources = len(sums)
    rng = np.random.RandomState(seed)
    # weight[r, s] = how many times source s is drawn in resample r
    weights = np.stack([np.bincount(rng.randint(n_sources, size=n_sources), minlength=n_sources)
                        for _ in range(n_resamples)]).astype(float)
    point = sums.sum() / counts.sum()
    resampled = pd.DataFrame((weights @ sums.values) / (weights @ counts.values), columns=sums.columns)
    return point, resampled


def _with_ci(point, resampled, name):
    low, high = np.nanpercentile(resampled.values, [2.5, 97.5], axis=0)
    return pd.DataFrame({name: point.values, "ci_low": low, "ci_high": high}, index=point.index)


def protection_table(scores, impostor_floor, cells=("target_set", "quality", "judge"), clean="clean",
                     n_resamples=1000, seed=0):
    """PI′ per shield and cell, with 95 % CI. `impostor_floor` = {judge: s_imp} (or 0 for every judge → old PI).
    Columns: s_clean, s_shield (mean M1 similarity to the clean source), PI, ci_low, ci_high."""
    cells = list(cells)
    point, resampled = bootstrap_cell_means(scores, "s_to_source", ["shield"] + cells, n_resamples=n_resamples,
                                            seed=seed)
    tables = []
    for shield in point.index.get_level_values("shield").unique():
        if shield == clean:
            continue
        clean_point = point.xs(clean, level="shield")
        shield_point = point.xs(shield, level="shield").reindex(clean_point.index)
        shield_boot, clean_boot = resampled.xs(shield, axis=1, level="shield"), resampled.xs(clean, axis=1, level="shield")
        floor = np.array([impostor_floor[judge] for judge in clean_point.index.get_level_values("judge")])
        pi_point = protection_index(clean_point, shield_point, floor)
        pi_boot = protection_index(clean_boot, shield_boot[clean_boot.columns], floor)
        table = _with_ci(pi_point, pi_boot, "PI")
        table.insert(0, "s_shield", shield_point.values)
        table.insert(0, "s_clean", clean_point.values)
        tables.append(pd.concat({shield: table}, names=["shield"]))
    return pd.concat(tables)


def rate_table(scores, tau, cells=("target_set", "quality", "judge"), clean="clean", n_resamples=1000, seed=0):
    """Per shield and cell, with 95 % CI: for shields the success rate (fraction of pairs with s_sh < τ_judge),
    for `clean` the clean-swap pass rate (fraction with s_cl ≥ τ_judge, the ceiling). `tau` = {judge: τ}."""
    cells = list(cells)
    thresholds = scores.judge.astype(str).map(tau).astype(float).values
    scores = scores.assign(passes=(scores.s_to_source.values >= thresholds).astype(float))
    point, resampled = bootstrap_cell_means(scores, "passes", ["shield"] + cells, n_resamples=n_resamples, seed=seed)
    is_shield = point.index.get_level_values("shield") != clean
    point = point.where(~is_shield, 1 - point)                                   # success = 1 − pass for shields
    resampled = resampled.where(~np.broadcast_to(is_shield, resampled.shape), 1 - resampled)
    table = _with_ci(point, resampled, "rate")
    table.insert(0, "rate_kind", np.where(is_shield, "success (s_sh < τ)", "clean pass (s_cl ≥ τ)"))
    return table


def breaking_points(pi_table, quality_order, threshold=0.1):
    """Per (shield, other cells except quality): the mildest JPEG quality at which PI′ < threshold (None if never),
    scanning `quality_order` from mild to strong (e.g. none, 95, …, 50)."""
    def first_broken(group):
        by_quality = group.reset_index("quality").set_index("quality").PI.reindex(quality_order)
        broken = by_quality[by_quality < threshold]
        return broken.index[0] if len(broken) else None
    levels = [name for name in pi_table.index.names if name != "quality"]
    return pi_table.groupby(level=levels).apply(first_broken).rename(f"mildest q with PI′ < {threshold}")
