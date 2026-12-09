"""Mode 3: algorithmic world-frame aggregation of per-frame Mode-1 maps (no learning at this stage).

Rolling world canvas (0.2 m cells, 1024 x 1024 = 204.8 m square) re-centred by whole-cell shifts, so no
resampling error accumulates.  Per frame t:

  1. register   refine the odometry pose against the canvas: brute-force search over lateral offset and yaw on
                1 m class-probability maps (correlation of the map classes), coarse then fine; the correction is
                kept as a running offset (drift correction against the map built so far).  The shift along the
                driving direction is not searched: road maps are dominated by structure parallel to the motion
                (lane lines, edges), so that shift is unobservable almost everywhere, and a free search turns it
                into a random walk.  With noisy odometry the free SE(2) search made the trajectory worse than
                raw odometry; lateral + yaw makes it better and keeps the map-consistency gain (docs/REVIEW.md,
                round 3).
  2. fuse       weighted log-linear pooling (normalised geometric mean, i.e. a tempered product of experts):
                    A_c += w * log p_c,   W += w,   map = softmax(A / W)
                w = reliability(range) * confidence^2, reliability = exp(-x / 35 m): a cell is dominated by its
                closest, sharpest observations, which is where a monocular mapper is most accurate
  3. read out   the ego window (x 0..100, y -30..30) at 0.2 m is sampled back from a second, near canvas fused
                with reliability exp(-x / 5 m) (AggConfig.out_tau): ahead of the car each cell is decided by its
                nearest views.  Any other window, e.g. behind the car, can be read with readout_xy

Normalised pooling stays calibrated under the strong correlation of consecutive frames, where summing
log-likelihoods (independent-evidence Bayes) would become over-confident within a second.
"""
from __future__ import annotations

import math
from collections import deque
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
    # registration options (reg_lon=True with the others at 0 is the original free SE(2) search)
    reg_lag: int = 0            # register against a canvas holding only frames at least this many frames old
    reg_prior: float = 0.0      # Gaussian prior on the correction: score - prior * |delta / sigma|^2
    reg_sig_t: float = 0.3      # metres
    reg_sig_r: float = 0.5      # degrees
    reg_margin: float = 0.0     # accept a correction only if it beats the odometry pose by this score margin
    reg_lon: bool = False       # also search along the driving direction (unobservable on most roads)
    # near canvas: > 0 fuses a second canvas with reliability exp(-x / out_tau); the ego window ahead is read from
    # it, while registration and the read-out behind the car keep the range_tau canvas.  Ahead, a short scale lets
    # each cell be decided by its nearest views, which keeps thin lines: averaging the farther, coarser views washed
    # lane lines out, and a short range_tau alone starved the yaw registration of long-range support.  Behind the
    # car every cell was seen up close already, and averaging more of those views is better (docs/REVIEW.md)
    out_tau: float = 5.0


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
        if cfg.out_tau > 0:                                        # separate output canvas
            self.Ao, self.Wo = torch.zeros_like(self.A), torch.zeros_like(self.W)
            self.rel_o = torch.exp(-x[..., 0] / cfg.out_tau)
            # its weights fall to ~1e-9 at 100 m: normalise with an eps below the smallest weight, or the far cells'
            # pooled log-probabilities are divided by eps instead of their weight and flatten towards uniform
            # (argmax unchanged, confidence wrong)
            self.eps_o = cfg.eps * float(math.exp(-WIN.x_max / cfg.out_tau))
        if cfg.reg_lag > 0:                                        # lagged registration canvas
            self.Ar, self.Wr = torch.zeros_like(self.A), torch.zeros_like(self.W)
            self.queue: deque = deque()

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
            if self.cfg.reg_lag > 0:
                self.Ar = _shift(self.Ar, -int(shift[1]), -int(shift[0]))
                self.Wr = _shift(self.Wr, -int(shift[1]), -int(shift[0]))
            if self.cfg.out_tau > 0:
                self.Ao = _shift(self.Ao, -int(shift[1]), -int(shift[0]))
                self.Wo = _shift(self.Wo, -int(shift[1]), -int(shift[0]))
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
        return self.readout_xy(T_world_rig, self.win_xy)

    def readout_xy(self, T_world_rig: torch.Tensor, xy_rig: torch.Tensor,
                   near: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused probabilities (C, H, W) and evidence weight (1, H, W) at rig-frame points xy_rig (H, W, 2).  The
        canvas keeps what the car has passed, so the points may lie behind the car; read those with near=False
        (the range_tau canvas)."""
        use_near = near and self.cfg.out_tau > 0
        A_c, W_c = (self.Ao, self.Wo) if use_near else (self.A, self.W)
        g = self._canvas_grid(T_world_rig, xy_rig)[None]
        A = F.grid_sample(A_c[None], g, mode="bilinear", align_corners=False)[0]
        W = F.grid_sample(W_c[None], g, mode="bilinear", align_corners=False)[0]
        prob = torch.softmax(A / W.clamp_min(self.eps_o if use_near else self.cfg.eps), 0)
        return prob, W

    # ------------------------------------------------------------------ registration
    @torch.no_grad()
    def _register(self, prob: torch.Tensor, w: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        A_c, W_c = (self.Ar, self.Wr) if cfg.reg_lag > 0 else (self.A, self.W)
        acc = torch.zeros(3, device=self.dev, dtype=torch.float64)    # accumulated (dx, dy, dr) of `best`
        s_id = None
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
            DX, DY, DR = torch.meshgrid(ts if cfg.reg_lon else ts[n // 2:n // 2 + 1], ts, rs, indexing="ij")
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
            A = F.grid_sample(A_c[None, 1:].expand(len(DX), -1, -1, -1), g, align_corners=False)
            Wc = F.grid_sample(W_c[None].expand(len(DX), -1, -1, -1), g, align_corners=False)
            q = torch.softmax(torch.cat([F.grid_sample(A_c[None, :1].expand(len(DX), -1, -1, -1), g,
                                                        align_corners=False), A], 1) / Wc.clamp_min(cfg.eps), 1)[:, 1:]
            m = (Wc[:, 0] > 0.5).float() * ww[None]
            if float(m[len(DX) // 2].sum()) < cfg.min_overlap_w:      # identity candidate (odd grid)
                return torch.eye(3, device=self.dev, dtype=torch.float64)
            score = ((q * p[None]).sum(1) * m).sum((1, 2)) / m.sum((1, 2)).clamp_min(1e-6)
            tot = acc[None] + torch.stack([DX, DY, DR], 1).double()
            if cfg.reg_prior > 0:
                score = score.double() - cfg.reg_prior * ((tot[:, 0] / cfg.reg_sig_t) ** 2 + (tot[:, 1] / cfg.reg_sig_t) ** 2
                                                          + (tot[:, 2] / math.radians(cfg.reg_sig_r)) ** 2)
            if level == 0:
                s_id = float(score[len(DX) // 2])
            i = int(score.argmax())
            s_best = float(score[i])
            best = best @ Td[i]
            acc = tot[i]
            span_t, span_r = span_t / (n - 1) * 1.5, span_r / (n - 1) * 1.5
        if cfg.reg_margin > 0 and s_best - s_id < cfg.reg_margin:
            return torch.eye(3, device=self.dev, dtype=torch.float64)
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
        if cfg.register and float((self.Wr if cfg.reg_lag > 0 else self.W).sum()) > 0:
            d = self._register(prob, w, T)
            T = T @ d
            self.corr = T @ torch.linalg.inv(T_world_rig_odo.double())
        self._splat(self.A, self.W, prob, w, T)
        if cfg.out_tau > 0:
            self._splat(self.Ao, self.Wo, prob, self.rel_o * conf ** cfg.conf_pow, T)
        if cfg.reg_lag > 0:
            self.queue.append((prob, w, T))
            if len(self.queue) > cfg.reg_lag:
                self._splat(self.Ar, self.Wr, *self.queue.popleft())
        fused, W = self.readout(T)
        return fused, W, T

    def _splat(self, A_c: torch.Tensor, W_c: torch.Tensor, prob: torch.Tensor, w: torch.Tensor, T: torch.Tensor):
        """Add one frame (window probabilities, weights, world pose) to the canvas (A_c, W_c), in place."""
        cfg = self.cfg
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
        A_c[:, y0:y1, x0:x1] += lp * ws
        W_c[:, y0:y1, x0:x1] += ws


def _shift(x: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """Shift a (C, H, W) canvas content by whole cells, filling with zeros."""
    out = torch.zeros_like(x)
    H, W = x.shape[-2:]
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    if abs(dy) < H and abs(dx) < W:
        out[:, yd, xd] = x[:, ys, xs]
    return out
