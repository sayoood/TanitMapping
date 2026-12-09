"""Road-surface colour metrics (TanitBench colour track).

Errors are computed on target cells only (weight > 0: confident, sharply observed road-surface cells, see
tanitmap/data/colormap.target_weight), weighted by the target weight, split by
  seen      a camera of the current frame sees the cell's ground point
  occluded  seen, but the observed pixel differs from the target by > 0.15 (mean abs RGB): something else covers
            the road there now (vehicle, person, shadow change) -> de-occlusion quality
  unseen    no camera sees the cell now (out of view / behind the ego) -> gap filling (imagination)
and by range band.  L1 in grey levels (0..255), PSNR in dB.  MarkingContrast measures how much of the road
paint's contrast a map keeps (blur).
The reference baseline is the classic "real map": the current frame projected onto the ground, gaps filled with
the frame's mean road colour.
"""
from __future__ import annotations

import math

import torch

BANDS = ((0, 200), (200, 400), (400, 600), (600, 1000))       # GT rows at 0.1 m: 0-20, 20-40, 40-60, 60-100 m
BAND_NAMES = ("0-20m", "20-40m", "40-60m", "60-100m")
SUBSETS = ("all", "seen", "occluded", "unseen", "object")
PAINT = (2, 3, 4)                                               # lane line, crosswalk, arrow / text
ASPHALT = 1


def paint_mask(codes: torch.Tensor) -> torch.Tensor:
    return (codes == PAINT[0]) | (codes == PAINT[1]) | (codes == PAINT[2])


class MarkingContrast:
    """Luminance contrast of road paint (PAINT cells) against plain drivable surface, on target cells, weighted by
    the target weight, by range band, for named sources (target, model, real map, ...).  Paint is a few per cent
    of the road cells, so L1 hardly notices when a model blurs it away; the contrast does.  retention = a source's
    contrast / the target's."""

    def __init__(self, device="cuda"):
        self.dev = device
        self.s: dict[str, torch.Tensor] = {}       # name -> (bands, 4): sum wL paint, w paint, wL asphalt, w asphalt

    @torch.no_grad()
    def add(self, name: str, img: torch.Tensor, w: torch.Tensor, codes: torch.Tensor):
        """img (B, 3, H, W) in [0, 1]; w (B, 1, H, W) or (B, H, W); codes (B, H, W) GT raster."""
        img = img.float()
        L = 0.299 * img[:, 0] + 0.587 * img[:, 1] + 0.114 * img[:, 2]
        w = (w[:, 0] if w.dim() == 4 else w).float()
        if codes.dim() == 4:
            codes = codes[:, 0]
        p, a = paint_mask(codes).float() * w, (codes == ASPHALT).float() * w
        s = self.s.setdefault(name, torch.zeros(len(BANDS), 4, dtype=torch.float64, device=self.dev))
        for j, (r0, r1) in enumerate(BANDS):
            LL, pp, aa = L[:, r0:r1], p[:, r0:r1], a[:, r0:r1]
            s[j] += torch.stack([(LL * pp).sum(), pp.sum(), (LL * aa).sum(), aa.sum()]).double()

    def summary(self, ref: str = "target") -> dict:
        def c(t):
            return None if t[1] <= 0 or t[3] <= 0 else float(t[0] / t[1] - t[2] / t[3])

        out = {n: {"all": c(s.sum(0)), "by_range": {BAND_NAMES[j]: c(s[j]) for j in range(len(BANDS))}}
               for n, s in self.s.items()}
        if ref in out:
            r = out[ref]
            ratio = lambda a, b: a / b if a is not None and b else None
            for n, d in out.items():
                if n != ref:
                    d["retention"] = ratio(d["all"], r["all"])
                    d["retention_by_range"] = {k: ratio(d["by_range"][k], r["by_range"][k]) for k in BAND_NAMES}
        return out


def naive_realmap(obs: torch.Tensor) -> torch.Tensor:
    """obs (B, 5, H, W) from tanitmap.models.color.observe -> (B, 3, H, W) observed colour, gaps = mean colour."""
    rgb, v = obs[:, :3].float(), obs[:, 3:4].float()
    mean = (rgb * v).sum((2, 3), keepdim=True) / v.sum((2, 3), keepdim=True).clamp_min(1)
    return rgb * v + mean * (1 - v)


class ColorAccumulator:
    def __init__(self, device="cuda"):
        self.s = torch.zeros(len(SUBSETS), len(BANDS), 3, dtype=torch.float64, device=device)   # sum w|e|, w e^2, w

    @torch.no_grad()
    def add(self, pred, tgt, w, obs, obj=None):
        """pred, tgt (B, 3, 1000, 600) in [0, 1]; w (B, 1, 1000, 600) in [0, 1]; obs (B, 5, 1000, 600);
        obj (B, 1, 1000, 600): share of the cell's camera evidence on an object (obstacle tracks), or None."""
        pred, tgt, w = pred.float(), tgt.float(), w.float()
        ae = (pred - tgt).abs().mean(1, keepdim=True)
        se = ((pred - tgt) ** 2).mean(1, keepdim=True)
        seen = obs[:, 3:4] > 0.5
        occl = seen & ((obs[:, :3].float() - tgt).abs().mean(1, keepdim=True) > 0.15)
        masks = {"all": torch.ones_like(seen), "seen": seen, "occluded": occl, "unseen": ~seen,
                 "object": (obj > 0.5) if obj is not None else torch.zeros_like(seen)}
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
