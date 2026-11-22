"""The ONLY module that imports DF_RAP code (PROJECT.md §8.2). Works on GPU or CPU.

DF_RAP is used as released (never edited). Two things are done differently from DF_RAP's own entry points:
  * SimSwap is built by `SimSwap` below instead of DF_RAP's `fsModel`, which hard-codes `cuda:0`.
    Same generator, same weights, same ArcFace: the swap output is identical (verified, max diff 0.0 on GPU).
  * All paths are absolute, so callers can run from anywhere (no `os.chdir`).

Conventions (DF-RAP's code, keep them):
  * source / identity image x : 1x3x256x256 in [-1, 1]   (`load_source`)
  * target / attribute image t : 1x3x256x256 in [0, 1]    (`load_target`, = DF_RAP's `processorg_simswap`)
  * swap output                : 1x3x256x256 in [-1, 1]   (`denorm` → [0, 1] for saving)
  * shield budget epsilon      : on the [-1, 1] scale (0.05 ≈ 6.4/255)

Usage:
    import sys; sys.path.insert(0, "<repo>/src")
    import dfrap_api as api
    simG = api.load_simswap(); ComG, ComG_woj = api.load_comgan()
    x, t = api.load_source(path), api.load_target(api.T_SH)
    x_adv = api.shield(x, t, simG, ComG, ComG_woj, comgan=True, seed=0)   # DF-RAP
    x_pgd = api.shield(x, t, simG, ComG, ComG_woj, comgan=False, seed=0)  # plain PGD reference
    sw = api.swap(x_adv, t, simG)
    # PGD-EOT (third shield, DiffJPEG instead of ComGAN): see shields.py, which uses DiffJPEG / QF_TXT from here.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parents[1]
DFRAP = ROOT / "external" / "DF_RAP"   # upstream repo, set up by scripts/setup_dfrap.sh
SIMSWAP_G = DFRAP / "SimSwap" / "checkpoints" / "people" / "latest_net_G.pth"
ARCFACE = DFRAP / "SimSwap" / "arcface_model" / "arcface_checkpoint.tar"
COMGAN = DFRAP / "checkpoints" / "ComGAN" / "ComG_model.pt"
T_SH = DFRAP / "data" / "simswap_target" / "target.png"   # DF-RAP's target, used to compute every shield
QF_TXT = DFRAP / "data" / "qf.txt"   # ComGAN's JPEG quality distribution: line 1 = QFs (100 = no JPEG), line 2 = freqs
EPSILON = 0.05

# DF_RAP's modules import each other as top-level packages (`utils`, `net`, `deepfakes`), and the pickled ArcFace
# needs SimSwap's `models.*` importable → both folders go on sys.path (DF_RAP first).
for _p in (DFRAP / "SimSwap", DFRAP):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from attack import adv_attack, device as _dfrap_device          # noqa: E402  (DF_RAP)
from deepfakes import simswap_fake                               # noqa: E402  (DF_RAP)
from SimSwap.models.fs_networks import Generator_Adain_Upsample  # noqa: E402  (DF_RAP's SimSwap copy)
from DiffJPEG.DiffJPEG import DiffJPEG                           # noqa: E402,F401  (DF_RAP; used by shields.py)

# DF_RAP fixes its device at import time (cuda if available, else cpu), e.g. inside ComGAN's JPEG block.
# Everything must live on that same device, so it is not configurable.
DEVICE = _dfrap_device


class SimSwap(nn.Module):
    """Drop-in replacement for DF_RAP's `fsModel` at inference: exposes `.netArc` and the same forward signature,
    so DF_RAP's `adv_attack` and `simswap_fake` accept it unchanged. Note that the generator only receives the
    target and the identity vector: a shield on the source acts entirely through ArcFace."""

    def __init__(self):
        super().__init__()
        self.netG = Generator_Adain_Upsample(input_nc=3, output_nc=3, latent_size=512, n_blocks=9, deep=False)
        self.netG.load_state_dict(torch.load(str(SIMSWAP_G), map_location="cpu"))
        self.netArc = torch.load(str(ARCFACE), map_location="cpu")["model"].module

    def forward(self, img_id, img_att, latent_id, latent_att=None, for_G=True):
        return self.netG(img_att, latent_id)


def load_simswap():
    """SimSwap 224 'people' generator + ArcFace, frozen, on DEVICE."""
    return SimSwap().to(DEVICE).eval()


def load_comgan():
    """(ComG, ComG_woj): ComGAN generator with / without its differentiable JPEG block, frozen, on DEVICE."""
    ck = torch.load(str(COMGAN), map_location="cpu")
    return ck["ComG"].to(DEVICE).eval(), ck["ComG_woj"].to(DEVICE).eval()


def _load(path, size, tf):
    img = Image.open(path).convert("RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.BICUBIC)
    return tf(img).unsqueeze(0).to(DEVICE)


def load_source(path, size=256):
    """Source (identity) image → [-1, 1], as DF_RAP's `Image2tensor`."""
    return _load(path, size, T.Compose([T.ToTensor(), T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]))


def load_target(path, size=256):
    """Target (attribute) image → [0, 1], as DF_RAP's `processorg_simswap`."""
    return _load(path, size, T.ToTensor())


def denorm(x):
    """[-1, 1] → [0, 1]."""
    return ((x + 1) / 2).clamp(0, 1)


def shield(x, t, simG, ComG, ComG_woj, comgan=True, epsilon=EPSILON, seed=None):
    """DF-RAP shield (comgan=True) or plain PGD reference (comgan=False) for source x against target t.
    DF_RAP defaults: 10 PGD steps, step 0.01, random start. Returns x + delta in [-1, 1].
    Seed both RNGs: the random start uses np.random and ComGAN's quality factor uses torch."""
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)
    return adv_attack(x, ComG, ComG_woj, model=simG, device=DEVICE, epsilon=epsilon, img_att=t,
                      faketype="simswap", comgan=comgan, balance=1.0)


def swap(x, t, simG):
    """SimSwap: identity of x onto target t (no grad). Output in [-1, 1]."""
    return simswap_fake(t, x, simG)


@torch.no_grad()
def arcface_sim(a, b, simG):
    """ArcFace cosine similarity between two [-1, 1] images, scored as in DF_RAP's demo (ArcFace on [0, 1], 112 px)."""
    emb = lambda x: simG.netArc(F.interpolate(denorm(x), size=(112, 112)))
    return F.cosine_similarity(emb(a), emb(b)).item()
