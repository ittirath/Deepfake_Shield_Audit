"""Identity judges and image metrics (PROJECT.md §4.4). Images are 1x3xHxW (or Nx3xHxW) tensors in [-1, 1].

    fn = facenet_embedder(device)     # main judge: FaceNet (InceptionResnetV1, VGGFace2), independent of the shield
    ada = adaface_embedder(device)    # second independent judge: AdaFace IR-101 (WebFace12M)
    af = arcface_embedder(simG)       # optimistic judge: SimSwap's own ArcFace, the network the shield attacks
    cos(fn(a), fn(b))                 # identity similarity in [-1, 1]
    psnr(a, b)                        # dB, on the [0, 1] scale

Later (Phase 1): LPIPS / SSIM, protection index, success rate, bootstrap CIs.
"""
import importlib.util
from pathlib import Path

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
