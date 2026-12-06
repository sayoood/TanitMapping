"""Road-surface colour metrics (TanitBench colour track).

Errors are computed on target cells only (weight > 0: confident, sharply observed road-surface cells, see
tanitmap/data/colormap.target_weight), weighted by the target weight, split by
  seen      a camera of the current frame sees the cell's ground point
  occluded  seen, but the observed pixel differs from the target by > 0.15 (mean abs RGB): something else covers
            the road there now (vehicle, person, shadow change) -> de-occlusion quality
  unseen    no camera sees the cell now (out of view / behind the ego) -> gap filling (imagination)
and by range band.  L1 in grey levels (0..255), PSNR in dB.
The reference baseline is the classic "real map": the current frame projected onto the ground, gaps filled with
the frame's mean road colour.
"""
from __future__ import annotations

import math

import torch

BANDS = ((0, 200), (200, 400), (400, 600), (600, 1000))       # GT rows at 0.1 m: 0-20, 20-40, 40-60, 60-100 m
BAND_NAMES = ("0-20m", "20-40m", "40-60m", "60-100m")
SUBSETS = ("all", "seen", "occluded", "unseen")


def naive_realmap(obs: torch.Tensor) -> torch.Tensor:
    """obs (B, 5, H, W) from tanitmap.models.color.observe -> (B, 3, H, W) observed colour, gaps = mean colour."""
    rgb, v = obs[:, :3].float(), obs[:, 3:4].float()
    mean = (rgb * v).sum((2, 3), keepdim=True) / v.sum((2, 3), keepdim=True).clamp_min(1)
    return rgb * v + mean * (1 - v)


class ColorAccumulator:
    def __init__(self, device="cuda"):
        self.s = torch.zeros(len(SUBSETS), len(BANDS), 3, dtype=torch.float64, device=device)   # sum w|e|, w e^2, w

    @torch.no_grad()
    def add(self, pred, tgt, w, obs):
        """pred, tgt (B, 3, 1000, 600) in [0, 1]; w (B, 1, 1000, 600) in [0, 1]; obs (B, 5, 1000, 600)."""
        pred, tgt, w = pred.float(), tgt.float(), w.float()
        ae = (pred - tgt).abs().mean(1, keepdim=True)
        se = ((pred - tgt) ** 2).mean(1, keepdim=True)
        seen = obs[:, 3:4] > 0.5
        occl = seen & ((obs[:, :3].float() - tgt).abs().mean(1, keepdim=True) > 0.15)
        masks = {"all": torch.ones_like(seen), "seen": seen, "occluded": occl, "unseen": ~seen}
        for i, k in enumerate(SUBSETS):
            wm = w * masks[k]
            for j, (r0, r1) in enumerate(BANDS):
                ww = wm[..., r0:r1, :]
                self.s[i, j, 0] += (ww * ae[..., r0:r1, :]).sum().double()
                self.s[i, j, 1] += (ww * se[..., r0:r1, :]).sum().double()
                self.s[i, j, 2] += ww.sum().double()

    def summary(self) -> dict:
        def stat(t):
            l1, mse, ws = float(t[0]), float(t[1]), float(t[2])
            if ws <= 0:
                return {"L1": None, "PSNR": None, "weight": 0.0}
            return {"L1": 255 * l1 / ws, "PSNR": 10 * math.log10(1.0 / max(mse / ws, 1e-12)), "weight": ws}
        out = {}
        for i, k in enumerate(SUBSETS):
            d = stat(self.s[i].sum(0))
            d["by_range"] = {BAND_NAMES[j]: stat(self.s[i, j]) for j in range(len(BANDS))}
            out[k] = d
        return out
