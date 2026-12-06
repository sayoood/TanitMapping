"""Image encoder: a DINOv3 foundation backbone (ConvNeXt-T by default; ConvNeXt-S, ViT-S/16 as options) + FPN neck.

The encoder is shared by every camera and never sees camera identity or calibration: it is a purely local,
translation-equivariant function of pixels, so it can run on any number of cameras of any size.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

BACKBONES = {
    "dinov3_convnext_tiny": "facebook/dinov3-convnext-tiny-pretrain-lvd1689m",
    "dinov3_convnext_small": "facebook/dinov3-convnext-small-pretrain-lvd1689m",   # same widths, 27 blocks in stage 3
    "dinov3_vits16": "facebook/dinov3-vits16-pretrain-lvd1689m",
    "dinov3_vitb16": "facebook/dinov3-vitb16-pretrain-lvd1689m",
}


def gn(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(min(32, c // 4), c)


class ConvBNAct(nn.Sequential):
    def __init__(self, cin, cout, k=3):
        super().__init__(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), gn(cout), nn.GELU())


class Backbone(nn.Module):
    """Returns features at strides (4, 8, 16, 32)."""

    def __init__(self, name: str = "dinov3_convnext_tiny", pretrained: bool = True):
        super().__init__()
        from transformers import AutoConfig, AutoModel

        hf = BACKBONES.get(name, name)
        self.is_vit = "vit" in name
        if pretrained:
            self.m = AutoModel.from_pretrained(hf)
        else:
            self.m = AutoModel.from_config(AutoConfig.from_pretrained(hf))
        if self.is_vit:
            d = self.m.config.hidden_size
            self.channels = (d // 4, d // 2, d, d)
            self.vit_proj = nn.ModuleList([
                nn.Sequential(nn.ConvTranspose2d(d, d // 4, 4, 4), gn(d // 4), nn.GELU()),
                nn.Sequential(nn.ConvTranspose2d(d, d // 2, 2, 2), gn(d // 2), nn.GELU()),
                nn.Identity(),
                nn.Sequential(nn.Conv2d(d, d, 3, 2, 1), gn(d), nn.GELU()),
            ])
        else:
            self.channels = tuple(self.m.config.hidden_sizes)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = (x - self.mean) / self.std
        if not self.is_vit:
            hs = self.m(pixel_values=x, output_hidden_states=True).hidden_states
            return list(hs[1:5])
        B, _, H, W = x.shape
        ph, pw = (-H) % 16, (-W) % 16
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph))
        out = self.m(pixel_values=x, output_hidden_states=True)
        tok = out.last_hidden_state
        n_reg = 1 + self.m.config.num_register_tokens
        h, w = x.shape[-2] // 16, x.shape[-1] // 16
        f = tok[:, n_reg:].transpose(1, 2).reshape(B, -1, h, w)
        return [p(f) for p in self.vit_proj]


class FPNNeck(nn.Module):
    """Fuse strides 8/16/32 into one stride-8 map (c8) and a stride-4 map (c4) for the fine branch."""

    def __init__(self, in_ch: tuple, c8: int = 128, c4: int = 48):
        super().__init__()
        self.l8, self.l16, self.l32 = (nn.Conv2d(in_ch[i], c8, 1) for i in (1, 2, 3))
        self.out8 = nn.Sequential(ConvBNAct(c8, c8), nn.Conv2d(c8, c8, 1))
        self.l4 = nn.Conv2d(in_ch[0], c4, 1)
        self.d8 = nn.Conv2d(c8, c4, 1)
        self.out4 = nn.Sequential(ConvBNAct(c4, c4), nn.Conv2d(c4, c4, 1))

    def forward(self, f: list[torch.Tensor]):
        p32 = self.l32(f[3])
        p16 = self.l16(f[2]) + F.interpolate(p32, size=f[2].shape[-2:], mode="bilinear", align_corners=False)
        p8 = self.l8(f[1]) + F.interpolate(p16, size=f[1].shape[-2:], mode="bilinear", align_corners=False)
        p8 = self.out8(p8)
        p4 = self.l4(f[0]) + F.interpolate(self.d8(p8), size=f[0].shape[-2:], mode="bilinear", align_corners=False)
        return p8, self.out4(p4)
