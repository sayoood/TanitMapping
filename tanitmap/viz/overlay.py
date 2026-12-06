"""Camera <-> BEV renderings: paint a BEV map into a camera image, and sample camera pixels onto the ground
plane ("real map" / orthophoto mode)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..geometry.bev import CLASS_COLORS, NOT_SEEN, BevGrid
from ..geometry.cameras import CameraBatch


def _lut(dev):
    lut = torch.zeros(256, 3, device=dev)
    for k, c in enumerate(CLASS_COLORS):
        lut[k] = torch.tensor(c, dtype=torch.float32, device=dev)
    return lut


@torch.no_grad()
def ground_lookup(cam: CameraBatch, H: int, W: int, grid: BevGrid, ground_z: float = 0.0, max_range: float | None = None):
    """For every pixel of camera 0: the BEV (i, j) where its ray meets the plane z = ground_z (rig frame).

    Returns ij (H, W, 2) float and valid (H, W) bool.
    """
    dev = cam.fw.device
    vv, uu = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float64),
                            torch.arange(W, device=dev, dtype=torch.float64), indexing="ij")
    uv = torch.stack([uu, vv], -1)[None]
    ray = cam.unproject(uv)[0]                                  # (H, W, 3) camera frame
    R = cam.T_rig_cam[0, :3, :3]
    o = cam.T_rig_cam[0, :3, 3]
    d = ray @ R.T                                               # rig frame directions
    t = (ground_z - o[2]) / d[..., 2]
    ok = (d[..., 2] < -1e-6) & (t > 0)
    p = o + t[..., None] * d
    ij = grid.xy_to_ij(p[..., :2])
    ok &= (ij[..., 0] >= -0.5) & (ij[..., 0] < grid.H - 0.5) & (ij[..., 1] >= -0.5) & (ij[..., 1] < grid.W - 0.5)
    if max_range is not None:
        ok &= p[..., 0] < max_range
    return ij, ok


@torch.no_grad()
def paint_codes(img: np.ndarray, cam: CameraBatch, codes: np.ndarray, grid: BevGrid, alpha: float = 0.55,
                ground_z: float = 0.0) -> np.ndarray:
    """img (H, W, 3) uint8 RGB in the camera's resolution; codes (Hg, Wg) uint8 -> blended RGB uint8."""
    H, W = img.shape[:2]
    ij, ok = ground_lookup(cam, H, W, grid, ground_z)
    i = ij[..., 0].round().long().clamp(0, grid.H - 1)
    j = ij[..., 1].round().long().clamp(0, grid.W - 1)
    c = torch.as_tensor(codes, device=ij.device).long()[i, j]
    ok &= c != NOT_SEEN
    col = _lut(ij.device)[c.clamp(0, 255)]
    out = torch.as_tensor(img, device=ij.device).float()
    a = (ok.float() * alpha)[..., None]
    out = out * (1 - a) + col * a
    return out.clamp(0, 255).byte().cpu().numpy()


@torch.no_grad()
def paint_probs(img: np.ndarray, cam: CameraBatch, probs: torch.Tensor, grid: BevGrid, alpha: float = 0.55,
                ground_z: float = 0.0, skip_class0: bool = True) -> np.ndarray:
    """Like paint_codes but from class probabilities (C, Hg, Wg); opacity follows confidence."""
    H, W = img.shape[:2]
    ij, ok = ground_lookup(cam, H, W, grid, ground_z)
    dev = ij.device
    g = grid.xy_to_norm(torch.zeros(1, device=dev))  # noqa: F841 (keeps signature symmetric)
    # bilinear sample of probabilities at the pixel footprints
    u = (ij[..., 1] + 0.5) / grid.W * 2 - 1
    v = (ij[..., 0] + 0.5) / grid.H * 2 - 1
    smp = F.grid_sample(probs[None].float().to(dev), torch.stack([u, v], -1)[None].float(), align_corners=False)[0]
    conf, cls = smp.max(0)
    if skip_class0:
        ok &= cls != 0
    col = _lut(dev)[cls]
    out = torch.as_tensor(img, device=dev).float()
    a = (ok.float() * alpha * conf.clamp(0, 1))[..., None]
    out = out * (1 - a) + col * a
    return out.clamp(0, 255).byte().cpu().numpy()


@torch.no_grad()
def paint_codes_rig(images: torch.Tensor, rig: dict, codes: torch.Tensor, grid: BevGrid, alpha: float = 0.5,
                    ground_z: float = 0.0) -> torch.Tensor:
    """images (N, 3, H, W) float [0,1] of one sample; rig tensor (1, N); codes (Hg, Wg) -> painted (N, 3, H, W)."""
    from ..geometry.project import unproject

    N, _, H, W = images.shape
    dev = images.device
    vv, uu = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32),
                            torch.arange(W, device=dev, dtype=torch.float32), indexing="ij")
    uv = torch.stack([uu, vv], -1).view(1, 1, -1, 2).expand(1, N, -1, -1)
    ray = unproject(rig, uv)[0]                                   # (N, P, 3)
    R, o = rig["T"][0, :, :3, :3], rig["T"][0, :, :3, 3]
    d = torch.einsum("nij,npj->npi", R, ray)
    t = (ground_z - o[:, None, 2]) / d[..., 2]
    ok = (d[..., 2] < -1e-6) & (t > 0)
    p = o[:, None] + t[..., None] * d
    ij = grid.xy_to_ij(p[..., :2])
    i = ij[..., 0].round().long()
    j = ij[..., 1].round().long()
    ok &= (i >= 0) & (i < grid.H) & (j >= 0) & (j < grid.W)
    c = codes.to(dev).long()[i.clamp(0, grid.H - 1), j.clamp(0, grid.W - 1)]
    ok &= c != NOT_SEEN
    col = _lut(dev)[c.clamp(0, 255)] / 255.0                     # (N, P, 3)
    a = (ok.float() * alpha)[..., None]
    x = images.permute(0, 2, 3, 1).reshape(N, -1, 3)
    x = x * (1 - a) + col * a
    return x.view(N, H, W, 3).permute(0, 3, 1, 2)


@torch.no_grad()
def ortho_sample(img: torch.Tensor, cams: CameraBatch, grid: BevGrid, ground_z: float = 0.0):
    """'Real map' mode: colour of the ground plane seen by each camera.

    img: (N, 3, H, W) float images (one per camera, same size); returns rgb (3, Hg, Wg), weight (Hg, Wg).
    Cameras are blended by pixel density (pixels per metre on the ground), so the sharpest view wins.
    """
    dev = img.device
    c = grid.centers(dev, torch.float64)
    p = torch.cat([c, torch.full_like(c[..., :1], ground_z)], -1)
    uv, valid, _ = cams.project_rig(p)
    # pixel density from the projection of a 1-cell step in x and y
    px, _, _ = cams.project_rig(p + torch.tensor([grid.res, 0, 0], device=dev, dtype=p.dtype))
    py, _, _ = cams.project_rig(p + torch.tensor([0, grid.res, 0], device=dev, dtype=p.dtype))
    dens = (torch.linalg.norm(px - uv, dim=-1) * torch.linalg.norm(py - uv, dim=-1)).clamp(1e-6)
    H, W = img.shape[-2:]
    gx = (uv[..., 0] + 0.5) / W * 2 - 1
    gy = (uv[..., 1] + 0.5) / H * 2 - 1
    smp = F.grid_sample(img, torch.stack([gx, gy], -1).float(), align_corners=False)  # (N, 3, Hg, Wg)
    w = valid.float() * dens.float()
    w = w / (w.sum(0, keepdim=True) + 1e-9) * valid.float()
    rgb = (smp * w[:, None]).sum(0)
    return rgb, valid.any(0).float() * dens.max(0).values.float()
