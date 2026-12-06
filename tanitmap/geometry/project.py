"""Batched camera projection on rig tensors (any number of cameras per sample, any camera model).

A *rig tensor* is a dict of tensors with leading dims (B, N):
    kind (B,N) long [0 f-theta, 1 pinhole], size (B,N,2), pp (B,N,2), fw (B,N,6), bw (B,N,6),
    max_theta (B,N), T (B,N,4,4) camera->rig, and optionally mask (B,N) bool for padded camera slots and
    sy (B,N) for an image stretched vertically by sy about the principal point (stretch_rig).
Pinhole cameras store fw = [0, fx, fy/fx, 0, 0, 0].
"""
from __future__ import annotations

import torch

from .cameras import CameraBatch

KEYS = ("kind", "size", "pp", "fw", "bw", "max_theta", "T")


def rig_from_cams(cams: list[CameraBatch], device=None, dtype=torch.float32) -> dict:
    """List (len B) of CameraBatch with equal N -> rig tensor."""
    def st(attr):
        return torch.stack([getattr(c, attr) for c in cams])
    r = {"kind": st("kind").long(), "size": st("size"), "pp": st("principal"), "fw": st("fw"), "bw": st("bw"),
         "max_theta": st("max_theta"), "T": st("T_rig_cam")}
    return {k: (v.to(device) if k == "kind" else v.to(device=device, dtype=dtype)) for k, v in r.items()}


def rig_to(rig: dict, device=None, dtype=None) -> dict:
    return {k: (v.to(device) if v.dtype in (torch.long, torch.bool) else v.to(device=device, dtype=dtype or v.dtype))
            for k, v in rig.items()}


def rig_index(rig: dict, idx) -> dict:
    """Select cameras along dim 1."""
    return {k: v[:, idx] for k, v in rig.items()}


def _poly(c: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for k in range(c.shape[-1] - 1, -1, -1):
        out = out * x + c[..., k]
    return out


def project(rig: dict, p: torch.Tensor):
    """p: (B, P, 3) rig-frame points (or (B, N, P, 3)).  Returns uv (B,N,P,2), valid (B,N,P), theta, pc (B,N,P,3)."""
    T = rig["T"]
    B, N = T.shape[:2]
    Tinv = torch.linalg.inv(T.float()).to(T.dtype)
    R, t = Tinv[..., :3, :3], Tinv[..., :3, 3]
    if p.ndim == 3:
        pc = torch.einsum("bnij,bpj->bnpi", R, p) + t[:, :, None]
    else:
        pc = torch.einsum("bnij,bnpj->bnpi", R, p) + t[:, :, None]
    x, y, z = pc.unbind(-1)
    rho = torch.sqrt(x * x + y * y).clamp_min(1e-9)
    theta = torch.atan2(rho, z)
    fw = rig["fw"][:, :, None]                       # (B,N,1,6)
    pp = rig["pp"][:, :, None]                       # (B,N,1,2)
    is_ft = (rig["kind"] == 0)[:, :, None]
    r_ft = _poly(fw, theta)
    zc = z.clamp_min(1e-6)
    fx = fw[..., 1]
    fy = fw[..., 1] * torch.where(fw[..., 2] > 0, fw[..., 2], torch.ones_like(fw[..., 2]))
    u = torch.where(is_ft, pp[..., 0] + r_ft * x / rho, pp[..., 0] + fx * x / zc)
    v = torch.where(is_ft, pp[..., 1] + r_ft * y / rho, pp[..., 1] + fy * y / zc)
    if "sy" in rig:                                  # vertically stretched image (ground-band magnification)
        v = pp[..., 1] + rig["sy"][:, :, None] * (v - pp[..., 1])
    size = rig["size"][:, :, None]
    valid = (theta < rig["max_theta"][:, :, None]) & torch.where(is_ft, torch.ones_like(is_ft), z > 1e-3)
    valid &= (u >= -0.5) & (u <= size[..., 0] - 0.5) & (v >= -0.5) & (v <= size[..., 1] - 0.5)
    if "mask" in rig:
        valid &= rig["mask"][:, :, None]
    return torch.stack([u, v], -1), valid, theta, pc


def unproject(rig: dict, uv: torch.Tensor) -> torch.Tensor:
    """uv (B, N, P, 2) -> unit rays in each camera frame (B, N, P, 3)."""
    pp = rig["pp"][:, :, None]
    d = uv - pp
    if "sy" in rig:
        d = torch.stack([d[..., 0], d[..., 1] / rig["sy"][:, :, None]], -1)
    r = torch.linalg.norm(d, dim=-1).clamp_min(1e-9)
    fw = rig["fw"][:, :, None]
    bw = rig["bw"][:, :, None]
    theta = _poly(bw, r)
    dfw = fw[..., 1:] * torch.arange(1, fw.shape[-1], device=fw.device, dtype=fw.dtype)
    for _ in range(4):  # Newton on fw(theta) = r
        theta = theta - (_poly(fw, theta) - r) / _poly(dfw, theta).clamp_min(1e-6)
    theta = theta.clamp(0, 3.0)
    ray_ft = torch.stack([torch.sin(theta) * d[..., 0] / r, torch.sin(theta) * d[..., 1] / r, torch.cos(theta)], -1)
    fx = fw[..., 1]
    fy = fw[..., 1] * torch.where(fw[..., 2] > 0, fw[..., 2], torch.ones_like(fw[..., 2]))
    ray_ph = torch.stack([d[..., 0] / fx, d[..., 1] / fy, torch.ones_like(r)], -1)
    ray_ph = ray_ph / torch.linalg.norm(ray_ph, dim=-1, keepdim=True)
    return torch.where((rig["kind"] == 0)[:, :, None, None], ray_ft, ray_ph)


def stretch_rig(rig: dict, sy: torch.Tensor) -> dict:
    """Image stretched vertically by sy (B, N) (pixel-centre convention): v' + 0.5 = sy (v + 0.5)."""
    out = dict(rig)
    sy = sy.to(rig["pp"].dtype)
    pp, size = rig["pp"].clone(), rig["size"].clone()
    pp[..., 1] = (pp[..., 1] + 0.5) * sy - 0.5
    size[..., 1] = size[..., 1] * sy
    out["pp"], out["size"] = pp, size
    out["sy"] = rig["sy"] * sy if "sy" in rig else sy
    return out


def scale_rig(rig: dict, s: float) -> dict:
    """Image resize by s (pixel-centre convention)."""
    out = dict(rig)
    out["size"] = rig["size"] * s
    out["pp"] = (rig["pp"] + 0.5) * s - 0.5
    fw_ft = rig["fw"] * s
    fw_ph = rig["fw"].clone()
    fw_ph[..., 1] = fw_ph[..., 1] * s
    out["fw"] = torch.where((rig["kind"] == 0)[..., None], fw_ft, fw_ph)
    k = torch.arange(rig["bw"].shape[-1], device=rig["bw"].device, dtype=rig["bw"].dtype)
    out["bw"] = rig["bw"] / s ** k
    return out
