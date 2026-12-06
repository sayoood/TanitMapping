"""Geometry-Grounded Set Lifting (GSL): camera features -> BEV, for any set of cameras.

For every BEV cell g and height hypothesis k, every camera c contributes one sample at pi_c(x_g, y_g, z_k(g)):
its feature (bilinear) and a geometric descriptor gamma that depends only on the 3-D relation between the
cell and the camera, never on the camera's identity:

    gamma = [ log range, sin(grazing angle), cos(off-axis angle), log2 px/m along x, log2 px/m along y,
              anchor elevation, cos / sin of the viewing azimuth ]

px/m is the Jacobian of the projection at the ground point (Jacobian Footprint Encoding): it tells the network
how many feature pixels cover one metre, i.e. how much detail a camera can deliver for that cell.  It makes
resolution, focal length, distortion and mounting height explicit instead of baked into the weights.

The samples of a cell form a SET, fused with multi-head attention pooling (softmax over all valid (c, k)).
Set pooling is permutation-invariant and well defined for any set size, so the same weights serve 1, 3 or 7
cameras.  A cell no camera sees gets a learned null token; the BEV network must then infer it (imagination).

Height hypotheses follow the viewing geometry: z_k = r_xy * tan(alpha_k), i.e. fixed elevation offsets, which
cover road slope and body pitch at a constant angular (= pixel) spacing at every range.

Ablation switches (MapperConfig): anchors="metric" uses fixed heights z_k = h_k instead; jfe=False replaces the
two px/m entries of gamma and the footprint-density coverage descriptor by constants (no resolution information).

Multi-resolution: stride-8 features are lifted to a 0.8 m grid and stride-4 features to a 0.4 m grid, so a BEV
cell and a feature pixel have comparable footprints at the ranges where each matters.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..geometry.bev import BevGrid
from ..geometry.project import project

G_DIM = 8


def set_pool(z: torch.Tensor, valid: torch.Tensor, null: torch.Tensor, heads: int, dens: torch.Tensor):
    """Masked multi-head softmax pooling over the (camera, height) set.

    z (B, N, C+H, K, P): values (first C) and attention logits (last H); valid (B, N, K, P) bool;
    dens (B, N, K, P) pixel density.  Returns (B, C + 3, P): pooled values + coverage descriptors.
    Written as plain tensor ops so torch.compile fuses it (forward and backward) into a few kernels.
    """
    B, N, CH, K, P = z.shape
    C = CH - heads
    Ch = C // heads
    vm = valid[:, :, None]                                                  # (B,N,1,K,P)
    logit = z[:, :, C:].float().masked_fill(~vm, -1e4)                     # (B,N,H,K,P)
    m = logit.amax(dim=(1, 3), keepdim=True)
    e = torch.exp(logit - m) * vm
    w = e / e.sum(dim=(1, 3), keepdim=True).clamp_min(1e-6)                # (B,N,H,K,P)
    val = z[:, :, :C].float().view(B, N, heads, Ch, K, P)
    fused = (val * w[:, :, :, None]).sum(dim=(1, 4)).reshape(B, C, P)
    any_v = (vm.sum(dim=(1, 3)) > 0).view(B, 1, P)
    fused = torch.where(any_v, fused, null.view(1, C, 1).float())
    # number of views of the cell (valid samples / anchors), NOT normalised by the rig size N: a camera that does
    # not see a cell must leave that cell's features untouched (non-interference, paper Prop. 1)
    frac = torch.log2(1 + vm.float().sum(dim=(1, 3)).view(B, 1, P) / K) / 2
    ld = torch.log2((dens * valid).amax(dim=(1, 2)).clamp_min(1e-3)).view(B, 1, P) / 4 * any_v
    conf = (m.view(B, heads, P).amax(1, keepdim=True).clamp(-20, 20) / 10) * any_v
    return torch.cat([fused, frac, ld, conf], 1)


_set_pool_compiled = None


def set_pool_fast(*args, **kw):
    global _set_pool_compiled
    if _set_pool_compiled is None:
        try:
            # one graph per shape: (lifting level) x (camera count); with the 0.2 m near level and 1-3 virtual
            # cameras that exceeds dynamo's default of 8 graphs, past which calls would silently run uncompiled
            import torch._dynamo

            for k in ("recompile_limit", "cache_size_limit"):
                if hasattr(torch._dynamo.config, k):
                    setattr(torch._dynamo.config, k, max(getattr(torch._dynamo.config, k), 32))
        except Exception:  # pragma: no cover
            pass
        try:
            _set_pool_compiled = torch.compile(set_pool, dynamic=False)
        except Exception:  # pragma: no cover - compile unavailable
            _set_pool_compiled = set_pool
    return _set_pool_compiled(*args, **kw)


class GeoLifter(nn.Module):
    def __init__(self, c_feat: int, grid: BevGrid, elev_deg=(-2.0, -1.0, 0.0, 1.0, 2.0), heads: int = 4,
                 stride: int = 8, z0: float = 0.0, compiled: bool = True, anchors: str = "elev", jfe: bool = True):
        super().__init__()
        assert c_feat % heads == 0
        assert anchors in ("elev", "metric")
        self.c, self.h, self.grid, self.stride = c_feat, heads, grid, stride
        self.anchors, self.jfe = anchors, jfe
        # hypothesis parameters: elevation angles in radians ("elev") or heights in metres ("metric")
        hyp = [math.radians(a) for a in elev_deg] if anchors == "elev" else [float(a) for a in elev_deg]
        self.register_buffer("alpha", torch.tensor(hyp), persistent=False)
        self.register_buffer("cells", grid.centers().view(-1, 2), persistent=False)
        self.z0 = z0
        self.compiled = compiled
        # value + attention logits computed on the image map (linear ops commute with bilinear sampling)
        self.to_vl = nn.Conv2d(c_feat, c_feat + heads, 1)
        self.geo = nn.Sequential(nn.Conv2d(G_DIM, 32, 1), nn.GELU(), nn.Conv2d(32, c_feat + heads, 1))
        self.null = nn.Parameter(torch.zeros(c_feat))
        self.out = nn.Conv2d(c_feat + 3, c_feat, 1)

    # ------------------------------------------------------------------ geometry (no learned parameters)
    @torch.no_grad()
    def geometry(self, rig: dict, feat_hw: tuple[int, int]) -> dict:
        """Everything that depends only on calibration.  For a fixed rig this is a constant: deploy precomputes it."""
        dev = rig["T"].device
        B, N = rig["T"].shape[:2]
        K = self.alpha.numel()
        xy = self.cells.to(dev)
        P = xy.shape[0]
        r = torch.linalg.norm(xy, dim=-1)
        if self.anchors == "elev":
            z = self.z0 + r[None] * torch.tan(self.alpha.to(dev))[:, None]             # (K, P)
            a_desc = self.alpha.to(dev) / math.radians(2.0)
        else:
            z = (self.z0 + self.alpha.to(dev))[:, None].expand(K, P)                    # (K, P) fixed heights
            a_desc = self.alpha.to(dev)                                                 # +-1 m ~ +-2 deg range
        pts =torch.cat([xy[None].expand(K, P, 2), z[..., None]], -1).reshape(1, K * P, 3).expand(B, -1, -1)
        pts = pts.to(rig["T"].dtype)
        uv, valid, theta, pc = project(rig, pts)                                        # (B,N,KP,..)
        d = 0.1
        ux, _, _, _ = project(rig, pts + pts.new_tensor([d, 0, 0]))
        uy, _, _, _ = project(rig, pts + pts.new_tensor([0, d, 0]))
        dens_x = (torch.linalg.norm(ux - uv, dim=-1) / d / self.stride).clamp(1e-4, 1e4)
        dens_y = (torch.linalg.norm(uy - uv, dim=-1) / d / self.stride).clamp(1e-4, 1e4)
        if not self.jfe:                                    # ablation: no resolution information anywhere
            dens_x, dens_y = torch.ones_like(dens_x), torch.ones_like(dens_y)
        o =rig["T"][..., :3, 3]                                                         # (B,N,3) camera centres
        dvec = pts[:, None] - o[:, :, None]                                              # rig-frame view vectors
        rng = torch.linalg.norm(dvec, dim=-1).clamp_min(0.1)
        sin_graze = (-dvec[..., 2] / rng).clamp(-1, 1)
        az = torch.atan2(dvec[..., 1], dvec[..., 0])
        a = a_desc.repeat_interleave(P)[None, None].expand(B, N, -1)
        gamma = torch.stack([torch.log(rng) / math.log(100.0), sin_graze * 10, torch.cos(theta),
                             torch.log2(dens_x) / 4, torch.log2(dens_y) / 4, a,
                             torch.cos(az), torch.sin(az)], -1)                        # (B,N,KP,8)
        H, W = feat_hw
        S = self.stride
        gx = (uv[..., 0] + 0.5) / (W * S) * 2 - 1
        gy = (uv[..., 1] + 0.5) / (H * S) * 2 - 1
        return {"grid": torch.stack([gx, gy], -1).view(B, N, K, P, 2), "valid": valid.view(B, N, K, P),
                "gamma": gamma.view(B, N, K, P, G_DIM).permute(0, 1, 4, 2, 3).contiguous(),   # (B,N,8,K,P)
                "dens": (dens_x * dens_y).sqrt().view(B, N, K, P)}

    # ------------------------------------------------------------------ fusion
    def forward(self, feat: torch.Tensor, geo: dict, pix_valid: torch.Tensor | None = None) -> torch.Tensor:
        """feat (B, N, C, h, w); pix_valid optional (B, N, 1, h, w) in [0, 1].  Returns (B, C, Hb, Wb)."""
        B, N, C, h, w = feat.shape
        K, P = geo["grid"].shape[2:4]
        f = self.to_vl(feat.flatten(0, 1))
        if pix_valid is not None:
            f = torch.cat([f, pix_valid.flatten(0, 1).to(f.dtype)], 1)
        g = geo["grid"].flatten(0, 1).to(f.dtype)                                       # (BN,K,P,2)
        s = F.grid_sample(f, g, mode="bilinear", padding_mode="zeros", align_corners=False)  # (BN,C',K,P)
        valid = geo["valid"].flatten(0, 1)
        if pix_valid is not None:
            valid = valid & (s[:, -1] > 0.5)
            s = s[:, :-1]
        gam = geo["gamma"].flatten(0, 1).to(f.dtype)                                    # (BN,8,K,P)
        z = (s + self.geo(gam)).view(B, N, C + self.h, K, P)
        pool = set_pool_fast if (self.compiled and torch.is_grad_enabled()) else set_pool
        out = pool(z, valid.view(B, N, K, P), self.null, self.h, geo["dens"].float())
        out = out.to(f.dtype).view(B, C + 3, self.grid.H, self.grid.W)
        return self.out(out)
