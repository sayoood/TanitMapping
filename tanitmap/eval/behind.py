"""The road behind the car: score the map Mode 2 and Mode 3 keep of the road already passed.

The front camera sees nothing behind the car, so the map there is a memory.  Mode 3 reads it from its world canvas
(WorldAggregator.readout_xy).  Mode 2 keeps the outputs that leave its grid in a trail canvas: a WorldAggregator
without registration, fed with Mode 2's own corrected poses, read back behind the car.

The reference is the clip's world-map GT, looked up with the true pose: data/corpus/semantic_maps/worldmap/
<clip_id>.worldmap.npz, 0.1 m cells, row = (world x - origin x) / res, col = (world y - origin y) / res, the same codes
as the per-frame GT (255 = never seen).  Cells without map evidence are left out of the scores and counted in
'coverage' (share of GT cells behind the car that the map has)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .. import paths
from ..geometry.bev import NOT_SEEN, BevGrid
from .metrics import SegAccumulator, ThinF1Accumulator

BEHIND = BevGrid(0.2, -30.0, 0.0, 30.0)          # 150 x 300 cells, row 0 is 30 m behind the rig
BEHIND_FINE = BevGrid(0.1, -30.0, 0.0, 30.0)     # 300 x 600, the scoring resolution
WORLDMAP = paths.DATA / "corpus/semantic_maps/worldmap"


def load_worldmap(clip_id: str, device) -> dict | None:
    f = WORLDMAP / f"{clip_id}.worldmap.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return {"cls": torch.from_numpy(z["cls"]).to(device),
            "origin": torch.tensor(np.asarray(z["origin"], np.float64), device=device), "res": float(z["res"])}


def behind_codes(wm: dict, T_world_rig: torch.Tensor) -> torch.Tensor:
    """(300, 600) uint8 GT codes of the window behind the car (x -30..0 m, |y| <= 30 m) at the true pose (3, 3)."""
    T = T_world_rig.double()
    xy = BEHIND_FINE.centers(T.device, torch.float64)
    w = xy @ T[:2, :2].T + T[:2, 2]
    ij = ((w - wm["origin"]) / wm["res"]).floor().long()
    H, W = wm["cls"].shape
    ok = (ij[..., 0] >= 0) & (ij[..., 0] < H) & (ij[..., 1] >= 0) & (ij[..., 1] < W)
    out = torch.full(xy.shape[:2], NOT_SEEN, dtype=torch.uint8, device=T.device)
    out[ok] = wm["cls"][ij[..., 0][ok], ij[..., 1][ok]]
    return out


class BehindScorer:
    def __init__(self, device="cuda", min_w: float = 0.05):
        self.seg = SegAccumulator(bands=(0, 100), device=device)       # one band: range bands do not apply behind
        self.thin = ThinF1Accumulator(device=device)
        self.min_w = min_w
        self.cov = [0.0, 0.0]

    @torch.no_grad()
    def add(self, prob02: torch.Tensor, W: torch.Tensor, codes: torch.Tensor):
        """prob02 (C, 150, 300) map probabilities, W (1, 150, 300) evidence weight, codes (300, 600)."""
        pf = F.interpolate(prob02[None].float(), scale_factor=2, mode="bilinear", align_corners=False)
        has = F.interpolate(W[None].float(), scale_factor=2, mode="nearest")[0, 0] > self.min_w
        seen = codes != NOT_SEEN
        self.cov[0] += float((seen & has).sum())
        self.cov[1] += float(seen.sum())
        c = torch.where(has, codes, torch.full_like(codes, NOT_SEEN))[None]
        self.seg.add(pf, c)
        self.thin.add(pf, c)

    def summary(self) -> dict:
        s = self.seg.summary()
        return {"mIoU": s["mIoU"], "iou": s["iou"], "frames": s["frames"], "cells": s["cells"], "ece": s["ece"],
                "coverage": self.cov[0] / max(self.cov[1], 1.0), "thin_f1": self.thin.summary()}
