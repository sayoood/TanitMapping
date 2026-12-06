"""Mode 2 (TanitMap-M2): recurrent BEV memory with ego-motion compensation and learned ego-motion correction.

State: lifted-evidence memories on both lifting grids, S04 (c4 x 256 x 160 at 0.4 m) and S08 (c8 x 128 x 80
at 0.8 m), plus an evidence channel E (decayed frame count), all in the rig frame of time t.

  1. prior motion      T_{t<-t-1} from odometry (may be noisy / drifting)
  2. warp              S' = warp(S_{t-1}, T_prior)                         (ego-motion compensation)
  3. correct           dxi = Reg(S'08, B08_t) in se(2): a local correlation volume (+-3 cells at 1.6 m) between
                       the warped memory and the current evidence drives a regression of (dx, dy, dyaw) with a
                       predicted std; S'' = warp(S_{t-1}, exp(dxi) T_prior)  (ego-motion correction)
  4. fuse              S_t = ConvGRU(S'', B_t, [log evidence, dt])         (gated update, identity at init)
  5. decode            the Mode-1 BEV network reads S_t instead of B_t

Initialised from Mode 1 (update gate open, candidate = current evidence), so Mode 2 starts at Mode-1 quality.
The corrector is supervised with the true relative pose under injected odometry noise and, implicitly, by
the map loss.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..geometry.bev import warp_bev
from .bevnet import CNBlock, LayerNorm2d
from .mapper import GRID04, GRID08, Mapper


def se2(dx, dy, dyaw):
    c, s = torch.cos(dyaw), torch.sin(dyaw)
    T = torch.zeros(dx.shape + (3, 3), device=dx.device, dtype=dx.dtype)
    T[..., 0, 0], T[..., 0, 1], T[..., 0, 2] = c, -s, dx
    T[..., 1, 0], T[..., 1, 1], T[..., 1, 2] = s, c, dy
    T[..., 2, 2] = 1
    return T


class PoseCorrector(nn.Module):
    """Regress a small SE(2) correction from the warped memory and the current evidence (0.8 m inputs)."""

    def __init__(self, c: int, c_red: int = 32, radius: int = 3, max_t: float = 1.5, max_r_deg: float = 3.0):
        super().__init__()
        self.r = radius
        self.red_m = nn.Sequential(nn.Conv2d(c, c_red, 1), LayerNorm2d(c_red))
        self.red_b = nn.Sequential(nn.Conv2d(c, c_red, 1), LayerNorm2d(c_red))
        n_corr = (2 * radius + 1) ** 2
        self.head = nn.Sequential(nn.Conv2d(n_corr + 2 * c_red, 96, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(96, 96, 3, stride=2, padding=1), nn.GELU(),
                                  nn.Conv2d(96, 128, 3, stride=2, padding=1), nn.GELU())
        self.fc = nn.Linear(128 + 1, 6)       # (dx, dy, dyaw) + log-std of each
        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)
        self.max_t, self.max_r = max_t, math.radians(max_r_deg)

    def forward(self, mem_w: torch.Tensor, cur: torch.Tensor, valid: torch.Tensor, dt: torch.Tensor):
        m = F.avg_pool2d(self.red_m(mem_w), 2)            # 1.6 m: a +-3 cell search covers +-4.8 m
        b = F.avg_pool2d(self.red_b(cur), 2)
        v = F.avg_pool2d(valid, 2)
        m = F.normalize(m.float(), dim=1).to(cur.dtype)
        b = F.normalize(b.float(), dim=1).to(cur.dtype)
        r = self.r
        mp = F.pad(m, (r, r, r, r))
        H, W = b.shape[-2:]
        corr = [(b * mp[..., i:i + H, j:j + W]).sum(1, keepdim=True) for i in range(2 * r + 1) for j in range(2 * r + 1)]
        x = torch.cat(corr + [m, b], 1) * v
        x = self.head(x)
        vv = F.adaptive_avg_pool2d(v, x.shape[-2:]).flatten(2)
        x = (x.flatten(2) * vv).sum(-1) / vv.sum(-1).clamp_min(1e-3)
        o = self.fc(torch.cat([x, dt[:, None].to(x.dtype)], 1)).float()
        d = torch.tanh(o[:, :3]) * torch.tensor([self.max_t, self.max_t, self.max_r], device=o.device)
        return d, o[:, 3:].clamp(-6, 3)


class ConvGRU(nn.Module):
    def __init__(self, c: int, k: int = 3):
        super().__init__()
        self.zr = nn.Conv2d(2 * c + 2, 2 * c, k, padding=k // 2)
        self.h = nn.Conv2d(2 * c + 2, c, k, padding=k // 2)
        # identity start: update gate open (z ~ 0.98), candidate = current evidence
        nn.init.zeros_(self.zr.weight)
        nn.init.constant_(self.zr.bias, 0.0)
        nn.init.zeros_(self.h.weight)
        nn.init.zeros_(self.h.bias)
        with torch.no_grad():
            self.zr.bias[:c] = 4.0

    def forward(self, h, x, aux):
        hx = torch.cat([h, x, aux], 1)
        z, r = torch.sigmoid(self.zr(hx)).chunk(2, 1)
        q = self.h(torch.cat([r * h, x, aux], 1)) + x
        return (1 - z) * h + z * q


class TemporalMapper(nn.Module):
    def __init__(self, m1: Mapper):
        super().__init__()
        self.m1 = m1
        c4, c8 = m1.cfg.c4, m1.cfg.c8
        self.pose = PoseCorrector(c8)
        self.gru04 = ConvGRU(c4)
        self.gru08 = ConvGRU(c8)
        self.refine08 = CNBlock(c8)
        self.c4, self.c8 = c4, c8

    def init_state(self, B: int, device, dtype=torch.float32):
        return {"S04": torch.zeros(B, self.c4, GRID04.H, GRID04.W, device=device, dtype=dtype),
                "S08": torch.zeros(B, self.c8, GRID08.H, GRID08.W, device=device, dtype=dtype),
                "E04": torch.zeros(B, 1, GRID04.H, GRID04.W, device=device, dtype=dtype),
                "E08": torch.zeros(B, 1, GRID08.H, GRID08.W, device=device, dtype=dtype)}

    def step(self, images, rig, state: dict | None, T_prior: torch.Tensor | None, dt: torch.Tensor,
             pix_valid=None, geo=None, correct: bool = True) -> tuple[dict, dict]:
        """One frame.  T_prior (B, 3, 3): SE(2) mapping previous-rig xy -> current-rig xy (from odometry)."""
        b04, b08, b02 = self.m1.lift(images, rig, pix_valid, geo)       # b02: near 0.2 m level, current frame only
        B = b08.shape[0]
        dtp = b08.dtype
        info = {}
        first = state is None or T_prior is None
        if first:
            state = self.init_state(B, b08.device, dtp)
            T_prior = torch.eye(3, device=b08.device, dtype=torch.float32).expand(B, 3, 3)
        T = T_prior.float()
        one08 = torch.ones(B, 1, GRID08.H, GRID08.W, device=b08.device)
        if correct and not first:
            Sw = warp_bev(torch.cat([state["S08"].float(), one08], 1), T, GRID08)
            d, logstd = self.pose(Sw[:, :-1].to(dtp), b08, Sw[:, -1:].to(dtp), dt)
            T = se2(d[:, 0], d[:, 1], d[:, 2]) @ T
            info["dpose"], info["dpose_logstd"] = d, logstd
        w08 = warp_bev(torch.cat([state["S08"].float(), state["E08"].float(), one08], 1), T, GRID08)
        one04 = torch.ones(B, 1, GRID04.H, GRID04.W, device=b04.device)
        w04 = warp_bev(torch.cat([state["S04"].float(), state["E04"].float(), one04], 1), T, GRID04)
        S08p, E08p = w08[:, :self.c8].to(dtp), (w08[:, self.c8:self.c8 + 1] * w08[:, -1:]).to(dtp)
        S04p, E04p = w04[:, :self.c4].to(dtp), (w04[:, self.c4:self.c4 + 1] * w04[:, -1:]).to(dtp)
        dtv = dt.view(B, 1, 1, 1).to(dtp)
        S08 = self.refine08(self.gru08(S08p, b08, torch.cat([torch.log1p(E08p), dtv.expand_as(E08p)], 1)))
        S04 = self.gru04(S04p, b04, torch.cat([torch.log1p(E04p), dtv.expand_as(E04p)], 1))
        out = self.m1.run_bev(S04, S08, b02)
        info["T_used"] = T
        new = {"S04": S04, "S08": S08, "E04": torch.clamp(E04p * 0.97 + 1.0, max=50.0),
               "E08": torch.clamp(E08p * 0.97 + 1.0, max=50.0), **info}
        return out, new
