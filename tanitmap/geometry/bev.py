"""BEV grid conventions (identical to the SAM3 GT).

Rig frame: +x forward, +y LEFT, +z up, origin at the rear axle on the road plane.
Raster:    row i  -> x = x_min + (i + 0.5) * res      (row 0 nearest)
           col j  -> y = -y_half + (j + 0.5) * res     (col 0 RIGHT edge, y = -y_half)
GT fine grid: res 0.1 m, x in [0, 100), y in [-30, 30)  -> 1000 x 600.
A grid of resolution k * 0.1 is the exact k x k average-pool of the fine grid.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

N_CLASSES = 8           # codes 0..7
NOT_SEEN = 255
CLASS_NAMES = ["seen-no-class", "drivable", "lane-line", "crosswalk", "arrow-text", "non-drivable-edge",
               "hatched", "sidewalk-verge"]
# the paved road surface: the cells the colour map covers.  Not 5 (non-drivable edge: kerbs, barriers) and not 7
# (sidewalk / verge: beside rural roads and motorways mostly grass and vegetation, which is not flat).
ROAD_SURFACE = (1, 2, 3, 4, 6)
# display colours (RGB) matching the GT renderer legend
CLASS_COLORS = [(70, 70, 70), (66, 114, 196), (255, 214, 0), (0, 210, 210), (255, 60, 220), (230, 30, 30),
                (255, 140, 0), (90, 200, 90)]
UNSEEN_COLOR = (12, 12, 12)


@dataclass(frozen=True)
class BevGrid:
    res: float = 0.1
    x_min: float = 0.0
    x_max: float = 100.0
    y_half: float = 30.0

    @property
    def H(self) -> int:  # rows (x)
        return int(round((self.x_max - self.x_min) / self.res))

    @property
    def W(self) -> int:  # cols (y)
        return int(round(2 * self.y_half / self.res))

    def centers(self, device=None, dtype=torch.float32) -> torch.Tensor:
        """(H, W, 2) cell centres (x, y) in the rig frame."""
        xs = self.x_min + (torch.arange(self.H, device=device, dtype=dtype) + 0.5) * self.res
        ys = -self.y_half + (torch.arange(self.W, device=device, dtype=dtype) + 0.5) * self.res
        X, Y = torch.meshgrid(xs, ys, indexing="ij")
        return torch.stack([X, Y], -1)

    def xy_to_ij(self, xy: torch.Tensor) -> torch.Tensor:
        i = (xy[..., 0] - self.x_min) / self.res - 0.5
        j = (xy[..., 1] + self.y_half) / self.res - 0.5
        return torch.stack([i, j], -1)

    def xy_to_norm(self, xy: torch.Tensor) -> torch.Tensor:
        """rig (x, y) -> grid_sample coordinates (u along cols/W, v along rows/H) in [-1, 1], align_corners=False."""
        u = (xy[..., 1] + self.y_half) / (2 * self.y_half) * 2 - 1
        v = (xy[..., 0] - self.x_min) / (self.x_max - self.x_min) * 2 - 1
        return torch.stack([u, v], -1)


FINE = BevGrid(0.1)


def codes_to_targets(codes: torch.Tensor, factor: int) -> tuple[torch.Tensor, torch.Tensor]:
    """codes (B, H, W) uint8 at 0.1 m -> (class fractions over seen sub-cells (B, C, H/f, W/f), seen fraction (B, 1, ...))."""
    c = codes.long()
    seen = (c != NOT_SEEN)
    oh = F.one_hot(torch.where(seen, c, torch.zeros_like(c)), N_CLASSES).permute(0, 3, 1, 2).float()
    oh = oh * seen[:, None].float()
    if factor > 1:
        oh = F.avg_pool2d(oh, factor)
        sf = F.avg_pool2d(seen[:, None].float(), factor)
    else:
        sf = seen[:, None].float()
    frac = oh / sf.clamp_min(1e-6)
    return frac, sf


def warp_bev(x: torch.Tensor, T_new_old: torch.Tensor, grid: BevGrid, mode: str = "bilinear") -> torch.Tensor:
    """Resample a BEV raster expressed in an old rig frame into a new rig frame.

    x: (B, C, H, W) in the old frame; T_new_old: (B, 3, 3) SE(2) homogeneous (maps old-frame xy to new-frame xy).
    For every new cell centre p_new we read the old raster at p_old = T_new_old^-1 p_new. Cells falling outside
    the old raster get zeros (callers carry a validity channel).
    """
    B = x.shape[0]
    c = grid.centers(x.device, x.dtype).view(1, -1, 2).expand(B, -1, -1)
    Tinv = torch.linalg.inv(T_new_old.to(x.dtype))
    p = torch.einsum("bij,bnj->bni", Tinv[:, :2, :2], c) + Tinv[:, None, :2, 2]
    g = grid.xy_to_norm(p).view(B, grid.H, grid.W, 2)
    return F.grid_sample(x, g, mode=mode, padding_mode="zeros", align_corners=False)


def se2_from_se3(T: torch.Tensor) -> torch.Tensor:
    """(.., 4, 4) -> (.., 3, 3) planar part (x, y, yaw)."""
    yaw = torch.atan2(T[..., 1, 0], T[..., 0, 0])
    c, s = torch.cos(yaw), torch.sin(yaw)
    out = torch.zeros(T.shape[:-2] + (3, 3), dtype=T.dtype, device=T.device)
    out[..., 0, 0], out[..., 0, 1], out[..., 1, 0], out[..., 1, 1] = c, -s, s, c
    out[..., 0, 2], out[..., 1, 2], out[..., 2, 2] = T[..., 0, 3], T[..., 1, 3], 1.0
    return out


def colorize(codes, unseen=UNSEEN_COLOR):
    """codes (H, W) uint8 numpy -> RGB uint8 display image (driver view: forward up, left side on the left).

    The raster convention is row 0 = nearest x, col 0 = y = -y_half (RIGHT); the display is that raster rotated
    by 180 degrees."""
    import numpy as np

    lut = np.zeros((256, 3), np.uint8)
    for k, col in enumerate(CLASS_COLORS):
        lut[k] = col
    lut[NOT_SEEN] = unseen
    return np.ascontiguousarray(lut[codes][::-1, ::-1])   # rot180: forward up, vehicle left on the left
