"""Residual U-Net purifier (PROJECT.md §4.7). Input and output: Nx3x256x256 in [-1, 1]. Blind: no QF input.

    net = ResidualUNet(base=64, levels=4)      # 64 → 128 → 256 → 512 channels, bottleneck 1024 at 16×16
    y = net(x_tilde)                           # = x_tilde − r(x_tilde), not clamped (training)
    purify = as_purifier(net)                  # no-grad callable for evaluation: clamped to [-1, 1]

The last conv is zero-initialised, so an untrained net is exactly the identity: the purifier starts by leaving
images alone and only learns what to remove (helps the clean inputs, condition C6).
"""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def double_conv(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.GroupNorm(8, c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.GroupNorm(8, c_out), nn.ReLU(inplace=True))


class Up(nn.Module):
    """Bilinear upsampling, 1×1 conv to the skip's width, concatenation with the skip, double conv."""

    def __init__(self, c_in, c_skip, c_out):
        super().__init__()
        self.reduce = nn.Conv2d(c_in, c_skip, 1)
        self.conv = double_conv(2 * c_skip, c_out)

    def forward(self, h, skip):
        h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([self.reduce(h), skip], dim=1))


class ResidualUNet(nn.Module):
    def __init__(self, base=64, levels=4):
        super().__init__()
        self.config = dict(base=base, levels=levels)
        widths = [base * 2 ** i for i in range(levels + 1)]          # 64, 128, 256, 512, 1024 (bottleneck)
        self.encoders = nn.ModuleList([double_conv(3, widths[0])] +
                                      [double_conv(widths[i], widths[i + 1]) for i in range(levels)])
        self.decoders = nn.ModuleList([Up(widths[i + 1], widths[i], widths[i]) for i in reversed(range(levels))])
        self.head = nn.Conv2d(widths[0], 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def residual(self, x):
        """r(x): what the purifier subtracts (≈ the shield δ plus JPEG artefacts on δ)."""
        skips, h = [], x
        for level, encoder in enumerate(self.encoders):
            h = encoder(h if level == 0 else F.max_pool2d(h, 2))
            skips.append(h)
        h = skips.pop()
        for decoder in self.decoders:
            h = decoder(h, skips.pop())
        return self.head(h)

    def forward(self, x):
        return x - self.residual(x)


def n_parameters(net):
    return sum(p.numel() for p in net.parameters())


def as_purifier(net, batch_size=16):
    """Evaluation callable: Nx3xHxW in [-1, 1] → purified, clamped to [-1, 1], no grad, in batches."""
    net.eval()

    @torch.no_grad()
    def purify(x):
        return torch.cat([net(x[i:i + batch_size]).clamp(-1, 1) for i in range(0, len(x), batch_size)])
    return purify


def save_checkpoint(path, net, optimizer=None, scheduler=None, **state):
    """Weights + architecture (+ optimiser / scheduler state and anything in `state`, e.g. epoch, best)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = dict(model=net.state_dict(), model_config=net.config, **state)
    if optimizer is not None:
        content["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        content["scheduler"] = scheduler.state_dict()
    torch.save(content, str(path) + ".tmp")
    Path(str(path) + ".tmp").replace(path)                         # atomic: a kill never leaves half a file


def load_purifier(path, device):
    """ResidualUNet from a checkpoint written by save_checkpoint, in eval mode."""
    content = torch.load(str(path), map_location="cpu")
    net = ResidualUNet(**content["model_config"])
    net.load_state_dict(content["model"])
    return net.to(device).eval()
