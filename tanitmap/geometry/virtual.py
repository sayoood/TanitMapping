"""Rig randomisation: synthesise new cameras (model, FOV, resolution, orientation, position) from a real one.

Re-projection is EXACT for any change of intrinsics and of orientation (a rotation about the optical centre
needs no depth).  A change of position uses the ground-plane homography: exact for the road surface, which is
what we map, approximate above it (far-field rays are treated as points at infinity).  Labels live in the rig
frame and do not change.  Training on these virtual rigs is what lets one real front camera teach a model that
must run on 1..7 cameras of any kind.

Also: the geometric ground ROI.  Only image rows that can see the mapped volume are fed to the network; the
band is computed from calibration alone, so it adapts to any mounting (rig A/B differ by 200 px in cy).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .project import project, unproject

# mapped volume used for the ROI (model BEV extent, slightly beyond the GT window)
ROI_X = (0.5, 102.4)
ROI_Y = 32.0
ROI_ELEV_DEG = 2.5     # highest height anchor ~ +2 deg elevation; keep a little context above it


def _rot(axis: str, a: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(a), torch.sin(a)
    o, z = torch.ones_like(a), torch.zeros_like(a)
    if axis == "x":
        m = [o, z, z, z, c, -s, z, s, c]
    elif axis == "y":
        m = [c, z, s, z, o, z, -s, z, c]
    else:
        m = [c, -s, z, s, c, z, z, z, o]
    return torch.stack(m, -1).view(*a.shape, 3, 3)


def roi_top(rig: dict, margin_px: float = 8.0) -> torch.Tensor:
    """Smallest image row (B, N) that sees the mapped volume (top of the ground band)."""
    dev, dt = rig["T"].device, rig["T"].dtype
    xs = torch.linspace(ROI_X[0], ROI_X[1], 40, device=dev, dtype=dt)
    ys = torch.linspace(-ROI_Y, ROI_Y, 33, device=dev, dtype=dt)
    X, Y = torch.meshgrid(xs, ys, indexing="ij")
    Z = 0.4 + X * math.tan(math.radians(ROI_ELEV_DEG))
    pts = torch.stack([X, Y, Z], -1).view(1, -1, 3).expand(rig["T"].shape[0], -1, -1)
    uv, valid, _, _ = project(rig, pts)
    v = torch.where(valid, uv[..., 1], torch.full_like(uv[..., 1], 1e9)).min(-1).values
    v = torch.where(v > 1e8, torch.zeros_like(v), v)
    return (v - margin_px).clamp_min(0)


def crop_rows(rig: dict, top: torch.Tensor, height: int) -> dict:
    out = dict(rig)
    out["pp"] = rig["pp"] - torch.stack([torch.zeros_like(top), top], -1)
    out["size"] = torch.stack([rig["size"][..., 0], torch.full_like(top, float(height))], -1)
    return out


def sample_virtual_rig(src: dict, n_virtual: int, width: int, height: int, gen: torch.Generator | None = None,
                       p_translate: float = 0.35, p_pinhole: float = 0.35, p_equidistant: float = 0.3) -> dict:
    """src: rig with one real camera per sample (B, 1).  Returns a virtual rig (B, n_virtual) of size width x height
    (already cropped to its ground band)."""
    B = src["T"].shape[0]
    dev, dt = src["T"].device, src["T"].dtype

    def U(lo, hi, *shape):
        return torch.rand(*shape, generator=gen).to(dev, dt) * (hi - lo) + lo

    nv = n_virtual
    # orientation offsets (yaw about rig z through the optical centre)
    if nv == 1:
        yaw = U(-12, 12, B, 1)
    elif nv == 2:
        s = U(18, 32, B, 1)
        yaw = torch.cat([s, -s], 1) + U(-5, 5, B, 2)
    else:
        s = U(34, 46, B, 1)
        yaw = torch.cat([s, torch.zeros_like(s), -s], 1) + U(-5, 5, B, 3)
    pitch = U(-5, 5, B, nv)
    roll = U(-3, 3, B, nv)
    # camera model and field of view
    r = torch.rand(B, nv, generator=gen).to(dev)
    kind_pin = r < p_pinhole
    kind_eqd = (r >= p_pinhole) & (r < p_pinhole + p_equidistant)
    if nv == 1:
        hfov = torch.where(kind_pin, U(55, 100, B, nv), U(70, 125, B, nv))
    else:
        hfov = torch.where(kind_pin, U(45, 80, B, nv), U(50, 90, B, nv))
    hf = torch.deg2rad(hfov) / 2
    W = float(width)
    f_pin = (W / 2) / torch.tan(hf)
    f_eqd = (W / 2) / hf
    # real-lens family: the source f-theta polynomial rescaled to the requested FOV
    src_fw = src["fw"][:, :1].expand(B, nv, 6)
    src_bw = src["bw"][:, :1].expand(B, nv, 6)
    src_r = _poly_eval(src_fw, hf)
    sc = (W / 2) / src_r.clamp_min(1.0)
    fw_ft = src_fw * sc[..., None]
    k = torch.arange(6, device=dev, dtype=dt)
    bw_ft = src_bw / sc[..., None] ** k
    fw = torch.zeros(B, nv, 6, device=dev, dtype=dt)
    bw = torch.zeros(B, nv, 6, device=dev, dtype=dt)
    fw = torch.where(kind_pin[..., None], torch.stack([torch.zeros_like(f_pin), f_pin, torch.ones_like(f_pin)] +
                                                      [torch.zeros_like(f_pin)] * 3, -1), fw)
    eq = torch.stack([torch.zeros_like(f_eqd), f_eqd] + [torch.zeros_like(f_eqd)] * 4, -1)
    eqb = torch.stack([torch.zeros_like(f_eqd), 1 / f_eqd] + [torch.zeros_like(f_eqd)] * 4, -1)
    fw = torch.where(kind_eqd[..., None], eq, fw)
    bw = torch.where(kind_eqd[..., None], eqb, bw)
    is_ft = ~(kind_pin | kind_eqd)
    fw = torch.where(is_ft[..., None], fw_ft, fw)
    bw = torch.where(is_ft[..., None], bw_ft, bw)
    kind = torch.where(kind_pin, torch.ones_like(r, dtype=torch.long), torch.zeros_like(r, dtype=torch.long))
    max_theta = torch.where(kind_pin, torch.full_like(hf, 1.55),     # pinhole: the image bounds decide
                            torch.minimum(src["max_theta"][:, :1].expand(B, nv) * 1.0, torch.full_like(hf, 1.75)))
    max_theta = torch.where(kind_eqd, torch.full_like(hf, 1.75), max_theta)
    # extrinsics: rotate the source camera about its own centre in the rig frame, optional translation
    Rs = src["T"][:, :1, :3, :3].expand(B, nv, 3, 3)
    Rp = _rot("z", torch.deg2rad(yaw)) @ _rot("y", torch.deg2rad(-pitch))   # rig-frame yaw, then pitch (positive = up)
    Rc = _rot("z", torch.deg2rad(roll))                                       # roll about the optical axis (cam z)
    R = Rp @ Rs @ Rc
    t = src["T"][:, :1, :3, 3].expand(B, nv, 3).clone()
    move = (torch.rand(B, nv, generator=gen).to(dev) < p_translate)[..., None]
    dtr = torch.stack([U(-0.8, 0.6, B, nv), U(-0.4, 0.4, B, nv), U(-0.35, 0.6, B, nv)], -1)
    t = t + torch.where(move, dtr, torch.zeros_like(dtr))
    T = torch.zeros(B, nv, 4, 4, device=dev, dtype=dt)
    T[..., :3, :3], T[..., :3, 3], T[..., 3, 3] = R, t, 1.0
    full_h = float(int(W * 0.75))
    rig = {"kind": kind, "size": torch.stack([torch.full_like(hf, W), torch.full_like(hf, full_h)], -1),
           "pp": torch.stack([torch.full_like(hf, (W - 1) / 2) + U(-0.03, 0.03, B, nv) * W,
                              torch.full_like(hf, (full_h - 1) / 2) + U(-0.08, 0.08, B, nv) * full_h], -1),
           "fw": fw, "bw": bw, "max_theta": max_theta, "T": T}
    top = roi_top(rig).clamp(max=full_h - height)
    return crop_rows(rig, top, height)


def _poly_eval(c, x):
    out = torch.zeros_like(x)
    for k in range(c.shape[-1] - 1, -1, -1):
        out = out * x + c[..., k]
    return out


def warp_grid(virt: dict, src: dict, src_hw: tuple[int, int], ground_z: float = 0.0, far: float = 1000.0):
    """Sampling grid mapping virtual pixels to the source image.  Returns grid (B, Nv, H, W, 2) in [-1, 1]
    (grid_sample, align_corners=False) and valid (B, Nv, H, W)."""
    B, Nv = virt["T"].shape[:2]
    W, H = int(virt["size"][0, 0, 0]), int(virt["size"][0, 0, 1])
    dev, dt = virt["T"].device, virt["T"].dtype
    vv, uu = torch.meshgrid(torch.arange(H, device=dev, dtype=dt), torch.arange(W, device=dev, dtype=dt), indexing="ij")
    uv = torch.stack([uu, vv], -1).view(1, 1, -1, 2).expand(B, Nv, -1, -1)
    ray = unproject(virt, uv)                                      # (B,Nv,P,3) cam
    R, o = virt["T"][..., :3, :3], virt["T"][..., :3, 3]
    d = torch.einsum("bnij,bnpj->bnpi", R, ray)                    # rig directions
    s = (ground_z - o[..., None, 2]) / d[..., 2].clamp(max=-1e-6)
    hits = (d[..., 2] < -0.02) & (s < far)
    s = torch.where(hits, s, torch.full_like(s, far))
    P = o[:, :, None] + s[..., None] * d                           # (B,Nv,P,3)
    so = src["T"][:, :1, :3, 3]                                    # far points: direction from the SOURCE centre
    P = torch.where(hits[..., None], P, so[:, :, None] + far * d)
    # unproject validity: rays past the virtual camera's own valid cone are invalid
    th = torch.atan2(torch.linalg.norm(ray[..., :2], dim=-1), ray[..., 2])
    ok_v = th < virt["max_theta"][..., None]
    src1 = {k: v[:, :1] for k, v in src.items()}
    uvs, ok, _, _ = project(src1, P.reshape(B, 1, Nv * H * W, 3))
    uvs = uvs.view(B, Nv, H * W, 2)
    ok = ok.view(B, Nv, H * W) & ok_v
    Hs, Ws = src_hw
    gx = (uvs[..., 0] + 0.5) / Ws * 2 - 1
    gy = (uvs[..., 1] + 0.5) / Hs * 2 - 1
    grid = torch.stack([gx, gy], -1).view(B, Nv, H, W, 2)
    return grid, ok.view(B, Nv, H, W)


def render_virtual(img: torch.Tensor, grid: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """img (B, C, Hs, Ws) float; grid (B, Nv, H, W, 2) -> (B, Nv, C, H, W); invalid pixels set to 0."""
    B, Nv, H, W, _ = grid.shape
    src = img[:, None].expand(B, Nv, *img.shape[1:]).reshape(B * Nv, *img.shape[1:])
    out = F.grid_sample(src, grid.reshape(B * Nv, H, W, 2).to(img.dtype), mode="bilinear", padding_mode="zeros",
                        align_corners=False)
    out = out.view(B, Nv, img.shape[1], H, W) * valid[:, :, None].to(out.dtype)
    return out


def mirror(img: torch.Tensor, rig: dict) -> tuple[torch.Tensor, dict]:
    """Left-right mirror of image(s) and rig: x_cam -> -x_cam, y_rig -> -y_rig.  BEV labels must flip columns."""
    out = dict(rig)
    W = rig["size"][..., 0]
    out["pp"] = torch.stack([W - 1 - rig["pp"][..., 0], rig["pp"][..., 1]], -1)
    S = torch.diag(torch.tensor([1.0, -1.0, 1.0, 1.0], device=img.device, dtype=rig["T"].dtype))
    M = torch.diag(torch.tensor([-1.0, 1.0, 1.0, 1.0], device=img.device, dtype=rig["T"].dtype))
    out["T"] = S @ rig["T"] @ M
    return img.flip(-1), out


def fixed_virtual_rig(src: dict, spec: dict) -> dict:
    """Deterministic virtual rig for evaluation (agnosticism suites).

    spec: model in {pinhole, equidistant, ftheta}, hfov (deg), width (px), yaws (list of deg, one per camera),
          pitch (deg, positive = up) / roll (deg), applied to every camera, t (metres [dx, dy, dz]), crop_ratio (rows / width).
    """
    B = src["T"].shape[0]
    dev, dt = src["T"].device, src["T"].dtype
    yaws = spec.get("yaws", [0.0])
    nv = len(yaws)
    W = float(spec.get("width", 960))
    Hc = max(32, int(round(W * spec.get("crop_ratio", 0.375) / 32)) * 32)
    hf = torch.full((B, nv), math_rad(spec.get("hfov", 100.0)) / 2, device=dev, dtype=dt)
    model = spec.get("model", "pinhole")
    if model == "pinhole":
        f = (W / 2) / torch.tan(hf)
        fw = torch.stack([torch.zeros_like(f), f, torch.ones_like(f)] + [torch.zeros_like(f)] * 3, -1)
        bw = torch.zeros_like(fw)
        kind = torch.ones(B, nv, dtype=torch.long, device=dev)
        max_theta = torch.full_like(hf, 1.55)
    elif model == "equidistant":
        f = (W / 2) / hf
        fw = torch.stack([torch.zeros_like(f), f] + [torch.zeros_like(f)] * 4, -1)
        bw = torch.stack([torch.zeros_like(f), 1 / f] + [torch.zeros_like(f)] * 4, -1)
        kind = torch.zeros(B, nv, dtype=torch.long, device=dev)
        max_theta = torch.full_like(hf, 1.75)
    else:
        src_fw = src["fw"][:, :1].expand(B, nv, 6)
        src_bw = src["bw"][:, :1].expand(B, nv, 6)
        sc = (W / 2) / _poly_eval(src_fw, hf).clamp_min(1.0)
        k = torch.arange(6, device=dev, dtype=dt)
        fw, bw = src_fw * sc[..., None], src_bw / sc[..., None] ** k
        kind = torch.zeros(B, nv, dtype=torch.long, device=dev)
        max_theta = src["max_theta"][:, :1].expand(B, nv).clone()
    yaw = torch.tensor(yaws, device=dev, dtype=dt).view(1, nv).expand(B, nv)
    pitch = torch.full((B, nv), float(spec.get("pitch", 0.0)), device=dev, dtype=dt)
    roll = torch.full((B, nv), float(spec.get("roll", 0.0)), device=dev, dtype=dt)
    Rs = src["T"][:, :1, :3, :3].expand(B, nv, 3, 3)
    R = _rot("z", torch.deg2rad(yaw)) @ _rot("y", torch.deg2rad(-pitch)) @ Rs @ _rot("z", torch.deg2rad(roll))
    t = src["T"][:, :1, :3, 3].expand(B, nv, 3) + torch.tensor(spec.get("t", [0, 0, 0]), device=dev, dtype=dt)
    T = torch.zeros(B, nv, 4, 4, device=dev, dtype=dt)
    T[..., :3, :3], T[..., :3, 3], T[..., 3, 3] = R, t, 1.0
    full_h = float(int(W * 0.75))
    rig = {"kind": kind, "size": torch.stack([torch.full_like(hf, W), torch.full_like(hf, full_h)], -1),
           "pp": torch.stack([torch.full_like(hf, (W - 1) / 2), torch.full_like(hf, (full_h - 1) / 2)], -1),
           "fw": fw, "bw": bw, "max_theta": max_theta, "T": T}
    top = roi_top(rig).clamp(max=full_h - Hc)
    return crop_rows(rig, top, Hc)


def math_rad(d: float) -> float:
    return d * math.pi / 180.0
