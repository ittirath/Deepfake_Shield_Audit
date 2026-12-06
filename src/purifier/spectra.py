"""What does the purifier have to remove? (notebook 04, motivates PROJECT.md §4.7 "Generalisation").

    radial_spectrum(delta)                      energy of δ per spatial frequency (0 = flat, 0.5 = Nyquist)
    surviving_share(x, x_shield, qualities)     ‖J_q(x+δ) − J_q(x)‖ / ‖δ‖: how much of the shield JPEG lets through

Expectation: plain PGD puts δ in high frequencies, which JPEG rounds away first; DF-RAP / PGD-EOT were optimised
through JPEG and push δ to lower frequencies that survive. A purifier trained on DF-RAP may therefore transfer
poorly to PGD (or not need to). Both functions take 1x3xHxW tensors in [-1, 1].
"""
import numpy as np
import torch

import compression


def radial_spectrum(delta, n_bins=64):
    """Mean power |FFT(δ)|² per radial frequency bin (averaged over channels). Returns (frequencies, power)."""
    d = delta[0].float().cpu().numpy()
    power = np.mean([np.abs(np.fft.fftshift(np.fft.fft2(channel))) ** 2 for channel in d], axis=0)
    h, w = power.shape
    fy, fx = np.meshgrid(np.fft.fftshift(np.fft.fftfreq(h)), np.fft.fftshift(np.fft.fftfreq(w)), indexing="ij")
    radius = np.sqrt(fx ** 2 + fy ** 2)
    edges = np.linspace(0, 0.5, n_bins + 1)
    which = np.digitize(radius.ravel(), edges) - 1
    keep = (which >= 0) & (which < n_bins)
    sums = np.bincount(which[keep], weights=power.ravel()[keep], minlength=n_bins)
    counts = np.bincount(which[keep], minlength=n_bins)
    return (edges[:-1] + edges[1:]) / 2, sums / np.maximum(counts, 1)


def surviving_share(x, x_shield, qualities):
    """{q name: ‖J_q(x+δ) − J_q(x)‖₂ / ‖δ‖₂} — 1 = shield untouched by JPEG, 0 = fully removed."""
    delta_norm = (x_shield - x).norm().item()
    return {("none" if q is None else str(q)):
            (compression.jpeg(x_shield, q) - compression.jpeg(x, q)).norm().item() / delta_norm for q in qualities}
