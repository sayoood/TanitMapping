"""Mode 3: algorithmic world-frame aggregation of per-frame Mode-1 maps (no learning at this stage).

Rolling world canvas (0.2 m cells, 1024 x 1024 = 204.8 m square) re-centred by whole-cell shifts, so no
resampling error accumulates.  Per frame t:

  1. register   refine the odometry pose against the canvas: brute-force SE(2) search on 1 m class-probability
                maps (correlation of the map classes), coarse then fine; the correction is kept as a running
                offset (drift correction against the map built so far)
  2. fuse       weighted log-linear pooling (normalised geometric mean, i.e. a tempered product of experts):
                    A_c += w * log p_c,   W += w,   map = softmax(A / W)
                w = reliability(range) * confidence^2, reliability = exp(-x / 35 m): a cell is dominated by its
                closest, sharpest observations, which is where a monocular mapper is most accurate
  3. read out   the ego window (x 0..100, y -30..30) at 0.2 m is sampled back from the canvas

Normalised pooling stays calibrated under the strong correlation of consecutive frames, where summing
log-likelihoods (independent-evidence Bayes) would become over-confident within a second.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..geometry.bev import BevGrid

WIN = BevGrid(0.2, 0.0, 100.0, 30.0)          # ego window, 500 x 300


@dataclass
class AggConfig:
    res: float = 0.2
    size: int = 1024
    range_tau: float = 35.0
    conf_pow: float = 2.0
    register: bool = True
    reg_res: float = 1.0
    search_t: float = 0.8       # +- metres
    search_r: float = 0.8       # +- degrees
    steps: int = 5
    min_overlap_w: float = 50.0
    eps: float = 1e-4


class WorldAggregator:
    def __init__(self, n_classes: int = 8, cfg: AggConfig = AggConfig(), device="cuda"):
        self.cfg, self.C, self.dev = cfg, n_classes, device
        S = cfg.size
        self.A = torch.zeros(n_classes, S, S, device=device)
        self.W = torch.zeros(1, S, S, device=device)
        self.origin = None            # world xy of canvas cell (0, 0) corner
        self.corr = torch.eye(3, device=device, dtype=torch.float64)   # drift correction (world <- odom-world)
        x = WIN.centers(device, torch.float32)
        self.win_xy = x                                            # (500, 300, 2) rig xy
        self.rel = torch.exp(-x[..., 0] / cfg.range_tau)           # (500, 300)

    # ------------------------------------------------------------------ canvas coordinates
    def _ensure(self, T_world_rig: torch.Tensor, margin: float = 8.0):
        """Keep the whole ego window (x 0..100 m, y +-30 m) inside the canvas.  The canvas is re-centred on the
        window centre (50 m ahead), not on the rig: centring on the rig would leave the far half of the window
        outside a 204.8 m canvas after ~5 m of travel."""
        S, r = self.cfg.size, self.cfg.res
        T = T_world_rig.double()
        corners = torch.tensor([[WIN.x_min, -WIN.y_half], [WIN.x_min, WIN.y_half], [WIN.x_max, -WIN.y_half],
                                [WIN.x_max, WIN.y_half]], dtype=torch.float64, device=T.device)
        cw = corners @ T[:2, :2].T + T[:2, 2]
        c = (torch.tensor([(WIN.x_min + WIN.x_max) / 2, 0.0], dtype=torch.float64, device=T.device)
             @ T[:2, :2].T + T[:2, 2])
        if self.origin is None:
            self.origin = ((c - S * r / 2) / r).floor() * r
            return
        lo = self.origin + margin
        hi = self.origin + S * r - margin
        if bool(((cw < lo) | (cw > hi)).any()):
            new_origin = ((c - S * r / 2) / r).floor() * r
            shift = ((new_origin - self.origin) / r).round().long()            # cells
            self.A = _shift(self.A, -int(shift[1]), -int(shift[0]))
            self.W = _shift(self.W, -int(shift[1]), -int(shift[0]))
            self.origin = self.origin + shift.double() * r

    def _canvas_grid(self, T_world_rig: torch.Tensor, xy_rig: torch.Tensor) -> torch.Tensor:
        """Normalised canvas coords for rig-frame points.  Canvas layout: row = world y, col = world x."""
        S, r = self.cfg.size, self.cfg.res
        R = T_world_rig[:2, :2].float()
        t = T_world_rig[:2, 2].float()
        w = xy_rig @ R.T + t
        o = self.origin.float()
        gx = (w[..., 0] - o[0]) / (S * r) * 2 - 1
        gy = (w[..., 1] - o[1]) / (S * r) * 2 - 1
        return torch.stack([gx, gy], -1)

    def readout(self, T_world_rig: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g = self._canvas_grid(T_world_rig, self.win_xy)[None]
        A = F.grid_sample(self.A[None], g, mode="bilinear", align_corners=False)[0]
        W = F.grid_sample(self.W[None], g, mode="bilinear", align_corners=False)[0]
        prob = torch.softmax(A / W.clamp_min(self.cfg.eps), 0)
        return prob, W

    # ------------------------------------------------------------------ registration
    @torch.no_grad()
    def _register(self, prob: torch.Tensor, w: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        k = int(round(cfg.reg_res / WIN.res))
        p = F.avg_pool2d(prob[None, 1:], k)[0]                        # map classes only
        ww = F.avg_pool2d(w[None, None], k)[0, 0]
        xy = F.avg_pool2d(self.win_xy.permute(2, 0, 1)[None], k)[0].permute(1, 2, 0)
        best = torch.eye(3, device=self.dev, dtype=torch.float64)
        span_t, span_r = cfg.search_t, math.radians(cfg.search_r)
        for level in range(2):
            n = cfg.steps
            ts = torch.linspace(-span_t, span_t, n, device=self.dev)
            rs = torch.linspace(-span_r, span_r, n, device=self.dev)
            DX, DY, DR = torch.meshgrid(ts, ts, rs, indexing="ij")
            DX, DY, DR = DX.reshape(-1), DY.reshape(-1), DR.reshape(-1)
            c, s = torch.cos(DR), torch.sin(DR)
            # candidate world poses: T' = T @ delta (delta in the rig frame)
            Td = torch.zeros(len(DX), 3, 3, device=self.dev, dtype=torch.float64)
            Td[:, 0, 0], Td[:, 0, 1], Td[:, 1, 0], Td[:, 1, 1] = c, -s, s, c
            Td[:, 0, 2], Td[:, 1, 2], Td[:, 2, 2] = DX, DY, 1
            Tc = (T @ best)[None] @ Td
            R = Tc[:, :2, :2].float()
            t = Tc[:, :2, 2].float()
            wpts = torch.einsum("nij,hwj->nhwi", R, xy) + t[:, None, None]
            o = self.origin.float()
            S_, r = cfg.size, cfg.res
            g = torch.stack([(wpts[..., 0] - o[0]) / (S_ * r) * 2 - 1, (wpts[..., 1] - o[1]) / (S_ * r) * 2 - 1], -1)
            A = F.grid_sample(self.A[None, 1:].expand(len(DX), -1, -1, -1), g, align_corners=False)
            Wc = F.grid_sample(self.W[None].expand(len(DX), -1, -1, -1), g, align_corners=False)
            q = torch.softmax(torch.cat([F.grid_sample(self.A[None, :1].expand(len(DX), -1, -1, -1), g,
                                                        align_corners=False), A], 1) / Wc.clamp_min(cfg.eps), 1)[:, 1:]
            m = (Wc[:, 0] > 0.5).float() * ww[None]
            if float(m[len(DX) // 2].sum()) < cfg.min_overlap_w:      # identity candidate (odd grid)
                return torch.eye(3, device=self.dev, dtype=torch.float64)
            score = ((q * p[None]).sum(1) * m).sum((1, 2)) / m.sum((1, 2)).clamp_min(1e-6)
            i = int(score.argmax())
            best = best @ Td[i]
            span_t, span_r = span_t / (n - 1) * 1.5, span_r / (n - 1) * 1.5
        return best

    # ------------------------------------------------------------------ main entry
    @torch.no_grad()
    def update(self, prob: torch.Tensor, T_world_rig_odo: torch.Tensor):
        """prob (C, 500, 300) Mode-1 probabilities on the ego window; T (3, 3) SE(2) odometry pose.

        Returns (fused prob (C, 500, 300), evidence weight (1, 500, 300), corrected pose (3, 3))."""
        cfg = self.cfg
        T = self.corr @ T_world_rig_odo.double()
        self._ensure(T)
        conf = prob.max(0).values
        w = self.rel * conf ** cfg.conf_pow
        if cfg.register and float(self.W.sum()) > 0:
            d = self._register(prob, w, T)
            T = T @ d
            self.corr = T @ torch.linalg.inv(T_world_rig_odo.double())
        g = self._canvas_grid(T, self.win_xy)                          # (500, 300, 2) where window cells land
        # splat by inverse sampling: canvas cells inside the window footprint read the window raster
        S, r = cfg.size, cfg.res
        Tinv = torch.linalg.inv(T).float()
        cs = (torch.arange(S, device=self.dev, dtype=torch.float32) + 0.5) * r
        # bounding box of the footprint in canvas cells
        gx = ((g[..., 0] + 1) / 2 * S).clamp(0, S - 1)
        gy = ((g[..., 1] + 1) / 2 * S).clamp(0, S - 1)
        x0, x1 = int(gx.min()), int(gx.max()) + 2
        y0, y1 = int(gy.min()), int(gy.max()) + 2
        X, Y = torch.meshgrid(cs[x0:x1] + float(self.origin[0]), cs[y0:y1] + float(self.origin[1]), indexing="xy")
        wxy = torch.stack([X, Y], -1)
        rxy = wxy @ Tinv[:2, :2].T + Tinv[:2, 2]
        wg = WIN.xy_to_norm(rxy)[None]
        logp = torch.log(prob.clamp_min(1e-4))
        lp = F.grid_sample(logp[None], wg, mode="bilinear", align_corners=False)[0]
        ws = F.grid_sample(w[None, None], wg, mode="bilinear", align_corners=False)[0]
        inside = ((wg.abs() <= 1).all(-1)).float()
        ws = ws * inside
        self.A[:, y0:y1, x0:x1] += lp * ws
        self.W[:, y0:y1, x0:x1] += ws
        fused, W = self.readout(T)
        return fused, W, T


def _shift(x: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """Shift a (C, H, W) canvas content by whole cells, filling with zeros."""
    out = torch.zeros_like(x)
    H, W = x.shape[-2:]
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    if abs(dy) < H and abs(dx) < W:
        out[:, yd, xd] = x[:, ys, xs]
    return out
