"""Identity judges and image metrics (PROJECT.md §4.4). Images are 1x3xHxW (or Nx3xHxW) tensors in [-1, 1].

    fn = facenet_embedder(device)     # main judge: FaceNet (InceptionResnetV1, VGGFace2), independent of the shield
    af = arcface_embedder(simG)       # optimistic judge: SimSwap's own ArcFace, the network the shield attacks
    cos(fn(a), fn(b))                 # identity similarity in [-1, 1]
    psnr(a, b)                        # dB, on the [0, 1] scale

Later (Phase 1): LPIPS / SSIM, protection index, success rate, bootstrap CIs.
"""
import torch
import torch.nn.functional as F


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
