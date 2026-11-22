"""PGD-EOT shield (PROJECT.md §3.5): DF-RAP's PGD loop with a random differentiable JPEG in place of ComGAN.

DF-RAP code is reached only through `dfrap_api` (DiffJPEG, qf.txt). The loop copies the SimSwap branch of DF-RAP's
`LinfPGDAttack.perturb` (same loss, epsilon, step, 10 steps, np.random start), so the three shields cost the same:

    plain PGD : T = identity
    DF-RAP    : T = ComGAN (learned U-Net + DiffJPEG at a QF drawn from qf.txt)
    PGD-EOT   : T = DiffJPEG at a QF drawn from qf.txt (same distribution) → isolates what ComGAN's learning adds

    x_eot = pgd_eot(x, t, simG, seed=0)     # x in [-1, 1], t in [0, 1] (as dfrap_api.shield)
"""
import numpy as np
import torch
import torch.nn.functional as F

import dfrap_api as api


def read_qf():
    """ComGAN's QF distribution from DF_RAP's qf.txt → (list of QFs, tensor of frequencies). QF 100 = no JPEG."""
    lines = api.QF_TXT.read_text().splitlines()
    qfs = [int(float(v)) for v in lines[0].split(",")]
    freqs = torch.tensor([float(v) for v in lines[1].split(",")])
    return qfs, freqs


class RandomDiffJPEG:
    """Differentiable JPEG at a QF sampled from qf.txt on every call (torch RNG, as ComGAN, so `seed=` covers it).
    Input and output in [-1, 1]. DF_RAP's DiffJPEG takes [0, 1] but already returns [-1, 1] (decompression.py), as
    ComGAN uses it, so the output is not rescaled."""

    def __init__(self, device=api.DEVICE, size=256):
        self.qfs, self.freqs = read_qf()
        self.jpeg = {qf: api.DiffJPEG(size, size, differentiable=True, quality=qf).to(device)
                     for qf in self.qfs if qf < 100}

    def sample_qf(self):
        return self.qfs[torch.multinomial(self.freqs, 1).item()]

    def __call__(self, img, quality=None):
        quality = self.sample_qf() if quality is None else quality
        return img if quality == 100 else self.jpeg[quality]((img + 1) / 2)


def pgd_eot(x, t, simG, epsilon=api.EPSILON, steps=10, step_size=0.01, seed=None, rand_jpeg=None):
    """PGD-EOT shield for source x against target t (one JPEG sample per step). Returns x + delta in [-1, 1].
    Seeds both RNGs like dfrap_api.shield: np for the random start, torch for the QF sampling."""
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)
    rand_jpeg = rand_jpeg or RandomDiffJPEG(x.device, x.shape[-1])
    clean_swap = api.swap(x, t, simG)   # the output the shield pushes away from (DF-RAP's `gen_noattack`)
    noise = np.random.uniform(-epsilon, epsilon, x.shape).astype("float32")
    adv = x.clone().detach() + torch.from_numpy(noise).to(x.device)
    for _ in range(steps):
        adv.requires_grad_(True)
        compressed = rand_jpeg(adv)
        identity = simG.netArc(F.interpolate(compressed, size=(112, 112)))
        identity = identity / identity.norm(p=2, dim=1, keepdim=True)
        loss = F.mse_loss(simG(compressed, t, identity, identity, True), clean_swap)
        grad, = torch.autograd.grad(loss, adv)
        adv = adv.detach() + step_size * grad.sign()
        adv = (x + (adv - x).clamp(-epsilon, epsilon)).clamp(-1, 1)
    return adv.detach()
