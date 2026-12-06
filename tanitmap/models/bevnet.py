"""BEV network: multi-scale ConvNeXt U-Net with a global transformer at 3.2 m (road topology / imagination).

Input grid 0.4 m (256 x 160 cells: x 0..102.4 m, y -32..32 m); output 0.2 m (512 x 320).

Designed for a bandwidth-bound device (Jetson Thor, ~273 GB/s unified memory): compute sits at coarse
resolutions; the 0.2 m output is a light refinement (pixel-shuffle, plus optionally near-range stride-4 evidence
lifted directly to 0.2 m, MapperConfig.near02) added to upsampled coarse logits, so the high-resolution stage
moves few bytes.
The same network is pretrained as a masked map autoencoder on ground-truth maps alone (Stage 0, map prior).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.BatchNorm2d):
    """Normalisation used across the BEV stack.  BatchNorm: one fused cuDNN kernel, folded into the preceding
    conv at deploy time (zero cost), unlike GroupNorm/LayerNorm which are bandwidth-bound passes on Thor."""

    def __init__(self, c, eps=1e-5):
        super().__init__(c, eps=eps)


class CNBlock(nn.Module):
    """Residual block of two dense 3x3 convolutions (tensor-core friendly; native depthwise kernels are slow on
    sm_110).  The last norm is zero-initialised so a new block starts as the identity."""

    def __init__(self, c, k=3, mlp=1, ls=None):
        super().__init__()
        h = int(c * mlp)
        self.c1 = nn.Conv2d(c, h, k, padding=k // 2, bias=False)
        self.n1 = LayerNorm2d(h)
        self.c2 = nn.Conv2d(h, c, k, padding=k // 2, bias=False)
        self.n2 = LayerNorm2d(c)
        nn.init.zeros_(self.n2.weight)

    def forward(self, x):
        return x + self.n2(self.c2(F.gelu(self.n1(self.c1(x)))))


class TBlock(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        h = self.n1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


def fourier_pos(H: int, W: int, n_freq: int = 4) -> torch.Tensor:
    xs = (torch.arange(H) + 0.5) / H
    ys = (torch.arange(W) + 0.5) / W * 2 - 1
    X, Y = torch.meshgrid(xs, ys, indexing="ij")
    out = []
    for k in range(n_freq):
        f = math.pi * 2 ** k
        out += [torch.sin(f * X), torch.cos(f * X), torch.sin(f * Y), torch.cos(f * Y)]
    return torch.stack(out, 0)  # (4 n_freq, H, W)


class BEVNet(nn.Module):
    """U-Net over four BEV scales: 0.4 / 0.8 / 1.6 / 3.2 m.

    x04: lifted stride-4 evidence on the 0.4 m grid (B, c04, 256, 160)
    x08: lifted stride-8 evidence on the 0.8 m grid (B, c08, 128, 80), merged at the 0.8 m level.
    x02: optional lifted stride-4 evidence on the near part of the 0.2 m grid (B, c02, h, 320), rows 0..h-1,
         added to the refinement features.
    Output logits on the 0.2 m grid (512 x 320) = upsampled 0.4 m logits + a light pixel-shuffle refinement.
    """

    def __init__(self, c04: int = 32, c08: int = 128, dims=(64, 160, 256, 384), depths=(1, 2, 2, 1),
                 t_blocks: int = 4, grid_hw=(256, 160), c_hr: int = 32, n_classes: int = 8, c02: int = 0):
        super().__init__()
        H, W = grid_hw
        self.register_buffer("pos", fourier_pos(H, W), persistent=False)
        self.stem = nn.Sequential(nn.Conv2d(c04 + self.pos.shape[0], dims[0], 3, padding=1, bias=False),
                                  LayerNorm2d(dims[0]), nn.GELU())
        self.enc = nn.ModuleList([nn.Sequential(*[CNBlock(d) for _ in range(n)]) for d, n in zip(dims, depths)])
        self.down = nn.ModuleList([nn.Sequential(nn.Conv2d(dims[i], dims[i + 1], 2, 2, bias=False),
                                                 LayerNorm2d(dims[i + 1])) for i in range(3)])
        self.merge08 = nn.Sequential(nn.Conv2d(dims[1] + c08, dims[1], 1, bias=False), LayerNorm2d(dims[1]), nn.GELU())
        hb, wb = H // 8, W // 8
        self.tpos = nn.Parameter(torch.zeros(1, hb * wb, dims[3]))
        nn.init.trunc_normal_(self.tpos, std=0.02)
        self.tblocks = nn.ModuleList([TBlock(dims[3], dims[3] // 64) for _ in range(t_blocks)])
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in (2, 1, 0):
            self.up.append(nn.Sequential(nn.Conv2d(dims[i + 1], dims[i], 1, bias=False), LayerNorm2d(dims[i])))
            self.dec.append(CNBlock(dims[i]))
        self.coarse = nn.Conv2d(dims[0], n_classes + 1, 1)
        self.hr = nn.Conv2d(dims[0], 4 * c_hr, 1)
        self.hr_conv = nn.Sequential(nn.Conv2d(c_hr, c_hr, 3, padding=1, bias=False), LayerNorm2d(c_hr), nn.GELU())
        self.hr_out = nn.Conv2d(c_hr, n_classes + 1, 1)
        nn.init.zeros_(self.hr_out.weight)
        nn.init.zeros_(self.hr_out.bias)
        if c02:                         # zero-initialised: a network with the near level starts as one without it
            self.near = nn.Conv2d(c02, c_hr, 1)
            nn.init.zeros_(self.near.weight)
            nn.init.zeros_(self.near.bias)
        self.n_classes = n_classes

    def encode(self, x04: torch.Tensor, x08: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(torch.cat([x04, self.pos.to(x04.dtype).expand(x04.shape[0], -1, -1, -1)], 1))
        feats = [self.enc[0](x)]
        x = self.down[0](feats[0])
        x = self.merge08(torch.cat([x, x08.to(x.dtype)], 1))
        feats.append(self.enc[1](x))
        x = self.enc[2](self.down[1](feats[1]))
        feats.append(x)
        x = self.enc[3](self.down[2](x))
        B, C, h, w = x.shape
        t = x.flatten(2).transpose(1, 2) + self.tpos.to(x.dtype)
        for b in self.tblocks:
            t = b(t)
        feats.append(t.transpose(1, 2).reshape(B, C, h, w))
        return feats

    def decode(self, feats: list[torch.Tensor], x02: torch.Tensor | None = None) -> dict:
        x = feats[-1]
        for j, i in enumerate((2, 1, 0)):
            x = F.interpolate(self.up[j](x), size=feats[i].shape[-2:], mode="bilinear", align_corners=False) + feats[i]
            x = self.dec[j](x)
        coarse = self.coarse(x)                                                  # (B, 9, 256, 160)
        up = F.interpolate(coarse, scale_factor=2, mode="bilinear", align_corners=False)
        h = F.pixel_shuffle(self.hr(x), 2)                                      # (B, c_hr, 512, 320)
        if x02 is not None:                                                      # near rows: direct 0.2 m evidence
            h = h + F.pad(self.near(x02.to(h.dtype)), (0, 0, 0, h.shape[-2] - x02.shape[-2]))
        y = self.hr_out(self.hr_conv(h))                                         # (B, 9, 512, 320)
        out = up + y
        return {"logits": out[:, :self.n_classes], "cov_logit": out[:, self.n_classes:], "coarse": coarse, "feat04": x}

    def forward(self, x04, x08, x02=None):
        return self.decode(self.encode(x04, x08), x02)
