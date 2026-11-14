"""Compression used for evaluation (PROJECT.md §4.3): real JPEG through Pillow, never ComGAN.

All functions take and return 1x3xHxW tensors in [-1, 1] (DF-RAP's convention for sources and shields), on the
input's device. Compression is applied to the *source* image only (the photo the user uploads); targets stay clean.

    png8(x)          8-bit round-trip: the `none` condition, so every condition shares the same quantisation
    jpeg(x, q)       Pillow JPEG at quality q (q=None → png8)
"""
import io

import numpy as np
import PIL
import torch
from PIL import Image

PILLOW_VERSION = PIL.__version__   # record it: JPEG encoders differ between versions
SUBSAMPLING = "4:2:0"              # chroma subsampling, fixed explicitly (= Pillow's default, = what platforms use)


def to_uint8(x):
    """1x3xHxW tensor in [-1, 1] → HxWx3 uint8 array (rounded)."""
    a = ((x.detach()[0].float().cpu().clamp(-1, 1) + 1) * 127.5).round()
    return a.permute(1, 2, 0).numpy().astype(np.uint8)


def from_uint8(a, device="cpu"):
    """HxWx3 uint8 array → 1x3xHxW tensor in [-1, 1]."""
    return (torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float() / 127.5 - 1).unsqueeze(0).to(device)


def png8(x):
    """8-bit round-trip (what saving as PNG does)."""
    return from_uint8(to_uint8(x), x.device)


def jpeg(x, q, subsampling=SUBSAMPLING):
    """JPEG-compress x at quality q (1–100) with Pillow, in memory. q=None → png8(x) (no compression)."""
    if q is None:
        return png8(x)
    buf = io.BytesIO()
    Image.fromarray(to_uint8(x)).save(buf, format="JPEG", quality=int(q), subsampling=subsampling)
    buf.seek(0)
    return from_uint8(np.asarray(Image.open(buf).convert("RGB")), x.device)
