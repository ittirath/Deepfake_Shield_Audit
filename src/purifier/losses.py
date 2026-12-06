"""Purifier loss (PROJECT.md §4.7): λ1·|P(x̃) − x|₁ + λ2·LPIPS(P(x̃), x) + λ3·(1 − cos(AF(P(x̃)), AF(x))).

AF = SimSwap's own ArcFace, the channel through which the shield acts (§3.1): the identity term asks for the
*identity* SimSwap reads to be restored, not pixel-perfect images. Since AF is also the optimistic judge, the
checkpoint is chosen and the results reported with FaceNet / AdaFace, never AF alone.

    loss_fn = PurifierLoss(simG, device, l1=1.0, lpips=0.5, identity=0.25)
    total, parts = loss_fn(purified, clean)       # parts: {"l1", "lpips", "identity"} as floats
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PurifierLoss(nn.Module):
    def __init__(self, simG, device, l1=1.0, lpips=0.5, identity=0.25):
        super().__init__()
        import lpips as lpips_package
        self.weights = dict(l1=l1, lpips=lpips, identity=identity)
        self.lpips = lpips_package.LPIPS(net="alex", verbose=False).to(device).eval()
        self.arcface = simG.netArc.eval()
        for p in list(self.lpips.parameters()) + list(self.arcface.parameters()):
            p.requires_grad_(False)

    def arcface_embedding(self, x):
        """Same preprocessing as metrics.arcface_embedder ([0, 1], 112 px), but with gradients."""
        return self.arcface(F.interpolate(((x + 1) / 2).clamp(0, 1), size=(112, 112)))

    def forward(self, purified, clean):
        parts = dict(l1=(purified - clean).abs().mean(),
                     lpips=self.lpips(purified, clean).mean())          # LPIPS takes [-1, 1]
        if self.weights["identity"] > 0:
            with torch.no_grad():
                clean_id = self.arcface_embedding(clean)
            parts["identity"] = (1 - F.cosine_similarity(self.arcface_embedding(purified), clean_id)).mean()
        total = sum(self.weights[name] * value for name, value in parts.items())
        return total, {name: value.item() for name, value in parts.items()}
