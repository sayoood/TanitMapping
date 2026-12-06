"""Road-surface colour head: the true, de-occluded colour of every 0.1 m map cell, without gaps.

Two sources are fused per cell:
  * direct evidence: the colour of the cell's ground point (z = 0) in every camera of the rig, sampled from the
    network input images through each camera's own projection and fused across cameras by footprint density
    (the sharpest view dominates, the inverse-variance argument of the paper's Prop. 3).  This keeps the full
    image detail wherever a camera sees the road, for any rig.
  * context: the BEV decoder features (0.4 m, global context from the transformer blocks), upsampled x4.
A small convolutional head predicts a copy gate g and a generated colour c; the output is
    rgb = g * observed + (1 - g) * c,      g = 0 where no camera sees the cell.
The gate learns, without any mask supervision, where the observed pixel is road surface (copy) and where it shows
something else (vehicles, people, the ego body) or nothing at all; there the head generates the road colour from
context (de-occlusion and gap filling).  Targets: scripts/data/build_colormap.py.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..geometry.bev import BevGrid
from ..geometry.project import project

GRID01 = BevGrid(0.1, 0.0, 102.4, 32.0)    # 1024 x 640 colour grid (the 0.2 m model grid at twice the resolution)
GT_ROWS01 = (0, 1000)                     # GT window x 0..100 m, y -30..30 m
GT_COLS01 = (20, 620)


def crop_gt01(x: torch.Tensor) -> torch.Tensor:
    return x[..., GT_ROWS01[0]:GT_ROWS01[1], GT_COLS01[0]:GT_COLS01[1]]


@torch.no_grad()
def ortho_geometry(rig: dict, img_hw: tuple[int, int], grid: BevGrid = GRID01) -> dict:
    """Calibration-only part (a constant for a fixed rig): where the ground point of each cell lies in each camera.
    Returns grid (B, N, P, 2) for grid_sample on the input images, valid (B, N, P), dens (B, N, P) = image pixels
    per 0.1 m cell along x times along y."""
    dev = rig["T"].device
    B = rig["T"].shape[0]
    c = grid.centers(dev, torch.float32).view(-1, 2)
    p = torch.cat([c, torch.zeros_like(c[:, :1])], -1)[None].expand(B, -1, -1).to(rig["T"].dtype)
    uv, valid, _, _ = project(rig, p)
    ux, _, _, _ = project(rig, p + p.new_tensor([grid.res, 0, 0]))
    uy, _, _, _ = project(rig, p + p.new_tensor([0, grid.res, 0]))
    dens = ((ux - uv).norm(dim=-1) * (uy - uv).norm(dim=-1)).float().clamp_min(1e-6)
    H, W = img_hw
    g = torch.stack([(uv[..., 0] + 0.5) / W * 2 - 1, (uv[..., 1] + 0.5) / H * 2 - 1], -1).float()
    return {"grid": g, "valid": valid, "dens": dens}


def observe(images: torch.Tensor, geo: dict, pix_valid: torch.Tensor | None = None, grid: BevGrid = GRID01):
    """Direct evidence (B, 5, H01, W01): density-weighted colour over cameras (3), any-camera validity (1) and the
    best footprint density (log2 px per cell / 4)."""
    B, N, _, H, W = images.shape
    P = geo["grid"].shape[2]
    g = geo["grid"].reshape(B * N, 1, P, 2).to(images.dtype)
    s = F.grid_sample(images.flatten(0, 1), g, mode="bilinear", padding_mode="zeros", align_corners=False)
    s = s.view(B, N, 3, P).float()
    valid = geo["valid"].float()
    if pix_valid is not None:                                  # virtual cameras: inside the re-rendered source image
        pv = F.grid_sample(pix_valid.flatten(0, 1).to(images.dtype), g, align_corners=False).view(B, N, P).float()
        valid = valid * (pv > 0.5).float()
    w = valid * geo["dens"]
    ws = w.sum(1)
    rgb = (s * w[:, :, None]).sum(1) / ws.clamp_min(1e-9)[:, None]
    any_v = (ws > 0).float()
    ld = (torch.log2((geo["dens"] * valid).amax(1).clamp_min(1e-6)) / 4).clamp(-3, 3) * any_v
    obs = torch.cat([rgb * any_v[:, None], any_v[:, None], ld[:, None]], 1)
    return obs.view(B, 5, grid.H, grid.W)


class ColorHead(nn.Module):
    def __init__(self, c_in: int = 64, c_up: int = 16, c: int = 32):
        super().__init__()
        self.up = nn.Conv2d(c_in, c_up * 16, 1)                # pixel shuffle x4: 0.4 m -> 0.1 m
        self.body = nn.Sequential(nn.Conv2d(c_up + 5, c, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(c, c, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(c, 4, 1))

    def forward(self, feat04: torch.Tensor, obs: torch.Tensor):
        f = F.pixel_shuffle(self.up(feat04), 4)
        y = self.body(torch.cat([f, obs.to(f.dtype)], 1)).float()
        valid = obs[:, 3:4].float()
        gate = torch.sigmoid(y[:, 3:4]) * valid
        rgb = gate * obs[:, :3].float() + (1 - gate) * torch.sigmoid(y[:, :3])
        return rgb, gate
