"""Setup check: the SimSwap half of DF_RAP/demo.ipynb (StarGAN skipped), run through src/dfrap_api.py.

Builds a plain-PGD and a DF-RAP (ComGAN) shield for DF_RAP's demo face, swaps it onto DF_RAP's
target with SimSwap, and also swaps the authors' Facebook-transmitted shields.

Usage (dfrap env, from anywhere; GPU if available, else CPU, ~1 min either way):
    python scripts/smoke_test.py

Expected ArcFace id-similarity(source, swap) (GTX 1660 Ti, torch 1.10.2+cu113):
    clean 0.723 | fb: pgd 0.672 | fb: DF-RAP 0.334      (fixed input files → reproducible)
    pgd, DF-RAP: ~0.15-0.35                              (fresh shields; GPU non-determinism → vary slightly per run)
i.e. both shields work, plain PGD is erased by Facebook compression, DF-RAP survives it.
Writes outputs/smoke/smoke_grid.png (top row: sources, bottom row: swaps).
"""
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch                                      # noqa: E402
import torch.nn.functional as F                   # noqa: E402
from torchvision.utils import save_image          # noqa: E402
import dfrap_api as api                           # noqa: E402

OUT = ROOT / "outputs" / "smoke"
DEMO = api.DFRAP / "data" / "images"

simG = api.load_simswap()
ComG, ComG_woj = api.load_comgan()
x = api.load_source(DEMO / "ori" / "celeba-000109.jpg")
t = api.load_target(api.T_SH)

start = time.time()
x_pgd = api.shield(x, t, simG, ComG, ComG_woj, comgan=False, seed=1234)
x_dfrap = api.shield(x, t, simG, ComG, ComG_woj, comgan=True, seed=1234)
print(f"[{api.DEVICE}] 2 shields in {time.time() - start:.1f}s, "
      f"Linf = {(x_pgd - x).abs().max():.4f} / {(x_dfrap - x).abs().max():.4f} (eps {api.EPSILON})")

srcs = {
    "clean": x,
    "pgd": x_pgd,
    "DF-RAP": x_dfrap,
    "fb: pgd": api.load_source(DEMO / "osn_adv" / "facebook" / "simswap_none_adv.jpg"),
    "fb: DF-RAP": api.load_source(DEMO / "osn_adv" / "facebook" / "simswap_com_adv.jpg"),
}
swaps = {k: api.swap(v, t, simG) for k, v in srcs.items()}
for k, sw in swaps.items():
    print(f"{k:12s} id-sim = {api.arcface_sim(x, sw, simG):.3f}   "
          f"MSE vs clean swap = {F.mse_loss(sw, swaps['clean']).item():.4f}")

OUT.mkdir(parents=True, exist_ok=True)
save_image(torch.cat([api.denorm(v) for v in [*srcs.values(), *swaps.values()]]), OUT / "smoke_grid.png", nrow=len(srcs))
print(f"→ {OUT.relative_to(ROOT)}/smoke_grid.png")
