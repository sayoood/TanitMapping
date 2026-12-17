"""TensorRT engines of a combined map (models/blend.py): one engine per part, calibration as engine inputs.

runtime.py folds one rig's calibration into the engine.  Here the calibration-only tensors of every lifting level
(sampling grid, descriptor embedding, validity, pixel density) are inputs instead, computed once per rig in PyTorch
("rig compilation"), so one engine pair serves every car of the same camera set and image size, and the test suites
(one calibration per clip) run through the same engines that a car would use.

  SingleIn     Mode 1 (the single-frame part):  images, pixel validity -> logits (1, 8, 512, 320)
  RecurrentIn  one Mode-2 step (the recurrent part), the same computation as TemporalMapper.step with correction on:
               images, pixel validity, memory state, odometry -> logits, new state, the motion used

Precision: the engines run in FP16 except
  FP32_SCOPES  the layers on coordinates and the masked pooling: the memory warps, the motion correction and its
               composition with the odometry.  In FP16 a point 100 m ahead lands up to 3 cm off on every frame; a
               model trained with exact coordinates (cfg.extra["exact_geometry"]) must get them exact here too.
  BF16_SCOPES  the memory update (ConvGRUs and the 0.8 m refinement), recurrent engine only.  The model was trained
               under bf16 autocast and its memory depends on that rounding: the same step in FP16 or FP32 (PyTorch
               FP32 as well) scores measurably lower on the memory part; in BF16 it matches.
The mix of the two parts runs in PyTorch in FP32.  Layer names are matched with runtime.scope_regex (the exporter
names nodes after the module's short name and numbers repeated calls: /warp08/, /warp08_1/).

TRTBlendMapper has the interface of BlendMapper, so scripts/eval/run_eval.py --trt runs any suite through the engines.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.blend import BlendMapper, mix
from ..models.lifter import GeoLifter, set_pool
from ..models.mapper import GRID04, GRID08, Mapper
from ..models.temporal import TemporalMapper, main_camera

FP32_SCOPES = ("/warp04/", "/warp08/", "/pose/", "/compose/", "/pool/")   # matched with runtime.scope_regex
BF16_SCOPES = ("/gru04/", "/gru08/", "/refine08/")
LEVELS = ("g8", "g4", "g2")
GEO_KEYS = ("grid", "emb", "valid", "dens")


def geo_names(levels) -> list[str]:
    return [f"{lv}_{k}" for lv in levels for k in GEO_KEYS]


@torch.no_grad()
def lift_inputs(lifter: GeoLifter, g: dict) -> list[torch.Tensor]:
    """Calibration-only inputs of one lifting level for one rig (B = 1): grid (N, K, P, 2), emb = the descriptor MLP
    on gamma (N, C + heads, K, P), valid (1, N, K, P) bool, dens (1, N, K, P)."""
    with torch.autocast("cuda", enabled=False):
        emb = lifter.geo(g["gamma"].flatten(0, 1).float())
    return [g["grid"].flatten(0, 1).float().contiguous(), emb.float().contiguous(), g["valid"].contiguous(),
            g["dens"].float().contiguous()]


def rig_inputs(m: Mapper, geo: dict) -> list[torch.Tensor]:
    out = []
    for lv, lifter in (("g8", m.lift8), ("g4", m.lift4), ("g2", getattr(m, "lift2", None))):
        if lifter is not None and lv in geo:
            out += lift_inputs(lifter, geo[lv])
    return out


class Pool(nn.Module):
    """set_pool as a module, so its layers carry the scope name /pool/ (kept in FP32: eager runs its softmax in FP32)."""

    def __init__(self, heads: int):
        super().__init__()
        self.h = heads

    def forward(self, z, valid, null, dens):
        return set_pool(z, valid, null, self.h, dens)


class LiftIn(nn.Module):
    """GeoLifter.forward with the calibration as inputs.  The pixel validity channel is always sampled; pv_on = 0
    switches its gate off, which equals the eager call without pix_valid."""

    def __init__(self, lifter: GeoLifter):
        super().__init__()
        self.l = lifter
        self.pool = Pool(lifter.h)

    def forward(self, feat, pv, grid, emb, valid, dens, pv_on):
        l = self.l
        N = feat.shape[0]
        K, P = grid.shape[1:3]
        f = torch.cat([l.to_vl(feat), pv.to(feat.dtype)], 1)
        s = F.grid_sample(f, grid.to(f.dtype), mode="bilinear", padding_mode="zeros", align_corners=False)
        v = valid & ((s[:, -1] > 0.5).view(1, N, K, P) | (pv_on < 0.5))
        z = (s[:, :-1] + emb.to(s.dtype)).view(1, N, l.c + l.h, K, P)
        out = self.pool(z, v, l.null, dens)
        out = out.to(f.dtype).view(1, l.c + 3, l.grid.H, l.grid.W)
        return l.out(out)


class Lifts(nn.Module):
    def __init__(self, m: Mapper):
        super().__init__()
        self.lift8, self.lift4 = LiftIn(m.lift8), LiftIn(m.lift4)
        self.lift2 = LiftIn(m.lift2) if hasattr(m, "lift2") else None

    def forward(self, p8, p4, v8, v4, pv_on, g):
        b08 = self.lift8(p8, v8, *g[0:4], pv_on)
        b04 = self.lift4(p4, v4, *g[4:8], pv_on)
        b02 = self.lift2(p4, v4, *g[8:12], pv_on) if self.lift2 is not None else None
        return b04, b08, b02


def features(m: Mapper, images, pix_valid):
    """images (N, 3, H, W), pix_valid (N, 1, H, W) -> p8, p4 and the validity at their strides (Mapper.features; the
    band sizes are multiples of 8, so the adaptive pooling there is a plain average pooling)."""
    H, W = images.shape[-2:]
    assert H % 8 == 0 and W % 8 == 0, (H, W)
    p8, p4 = m.neck(m.backbone(images))
    return p8, p4, F.avg_pool2d(pix_valid, 8), F.avg_pool2d(pix_valid, 4)


class SingleIn(nn.Module):
    """Mode 1 of the single-frame part: images (N, 3, H, W) in [0, 1], pix_valid (N, 1, H, W), pv_on (1,), the rig
    inputs of g8, g4 (and g2) -> logits (1, 8, 512, 320).  No temperature (the blend applies its own)."""

    def __init__(self, m: Mapper):
        super().__init__()
        self.m = m.eval()
        self.lifts = Lifts(m)

    def forward(self, images, pix_valid, pv_on, *g):
        p8, p4, v8, v4 = features(self.m, images, pix_valid)
        b04, b08, b02 = self.lifts(p8, p4, v8, v4, pv_on, g)
        return self.m.bev(b04, b08, b02)["logits"]


class Warp(nn.Module):
    """geometry.bev.warp_bev with the SE(2) inverse in closed form: T^-1 c = R^T (c - t) (kept in FP32)."""

    def __init__(self, grid):
        super().__init__()
        self.g = grid
        self.register_buffer("c", grid.centers().view(1, -1, 2).float(), persistent=False)

    def forward(self, x, T):
        R, t = T[:, :2, :2], T[:, :2, 2]
        p = torch.matmul(self.c - t[:, None], R)                       # row vectors: (c - t)^T R = (R^T (c - t))^T
        g = self.g.xy_to_norm(p).view(x.shape[0], self.g.H, self.g.W, 2)
        return F.grid_sample(x, g, mode="bilinear", padding_mode="zeros", align_corners=False)


class Compose(nn.Module):
    """T = se2(d) T_prior, with no correction on the first frame of a drive (kept in FP32)."""

    def forward(self, d, T_prior, first):
        d = d * (1 - first)[:, None]
        c, s = torch.cos(d[:, 2]), torch.sin(d[:, 2])
        z, o = torch.zeros_like(c), torch.ones_like(c)
        D = torch.stack([c, -s, d[:, 0], s, c, d[:, 1], z, z, o], -1).view(-1, 3, 3)
        return torch.bmm(D, T_prior)


class RecurrentIn(nn.Module):
    """One step of the recurrent part (TemporalMapper.step, correction on, eval mode).

    inputs : images (N, 3, H, W), pix_valid (N, 1, H, W), pv_on (1,), S04 (1, c4, 256, 160), S08 (1, c8, 128, 80),
             E04 (1, 1, 256, 160), E08 (1, 1, 128, 80), [P08, PE08 with several cameras], T_prior (1, 3, 3)
             previous-rig -> current-rig odometry, dt (1,) s, first (1,) 1 on the first frame of a drive (zero state,
             T_prior = I), then the rig inputs of g8, g4 (and g2)
    outputs: logits (1, 8, 512, 320), S04, S08, E04, E08, [P08, PE08], T_used (1, 3, 3)
    With several cameras the motion correction reads the main camera's own memory (P08, PE08); `main` is the index
    of that camera, fixed for the engine (the wrapper checks every rig against it)."""

    def __init__(self, tm: TemporalMapper, main: int | None):
        super().__init__()
        self.tm = tm.eval()
        self.lifts = Lifts(tm.m1)
        self.main = main
        self.warp04, self.warp08 = Warp(GRID04), Warp(GRID08)
        self.compose = Compose()

    def state_names(self) -> list[str]:
        return ["S04", "S08", "E04", "E08"] + ([] if self.main is None else ["P08", "PE08"])

    def _fuse08(self, S, E, b, T, dtv):
        c8 = self.tm.c8
        w = self.warp08(torch.cat([S, E, torch.ones_like(E)], 1), T)
        Sp, Ep = w[:, :c8], w[:, c8:c8 + 1] * w[:, -1:]
        S = self.tm.refine08(self.tm.gru08(Sp, b, torch.cat([torch.log1p(Ep), dtv.expand_as(Ep)], 1)))
        return S, torch.clamp(Ep * 0.97 + 1.0, max=50.0)

    def forward(self, images, pix_valid, pv_on, *a):
        ns = len(self.state_names())
        st, (T_prior, dt, first), g = a[:ns], a[ns:ns + 3], a[ns + 3:]
        S04, S08, E04, E08 = st[:4]
        tm, m = self.tm, self.tm.m1
        p8, p4, v8, v4 = features(m, images, pix_valid)
        b04, b08, b02 = self.lifts(p8, p4, v8, v4, pv_on, g)
        if self.main is None:
            bp, Sp, Ep = b08, S08, E08
        else:
            i = self.main
            g8 = [g[0][i:i + 1], g[1][i:i + 1], g[2][:, i:i + 1], g[3][:, i:i + 1]]
            bp = self.lifts.lift8(p8[i:i + 1], v8[i:i + 1], *g8, pv_on)
            Sp, Ep = st[4], st[5]
        Sw = self.warp08(torch.cat([Sp, torch.ones_like(Ep)], 1), T_prior)
        d, _ = tm.pose(Sw[:, :-1], bp, Sw[:, -1:], dt)
        T = self.compose(d, T_prior, first)
        w04 = self.warp04(torch.cat([S04, E04, torch.ones_like(E04)], 1), T)
        c4 = tm.c4
        S04p, E04p = w04[:, :c4], w04[:, c4:c4 + 1] * w04[:, -1:]
        dtv = dt.view(-1, 1, 1, 1)
        S08n, E08n = self._fuse08(S08, E08, b08, T, dtv)
        S04n = tm.gru04(S04p, b04, torch.cat([torch.log1p(E04p), dtv.expand_as(E04p)], 1))
        logits = m.bev(S04n, S08n, b02)["logits"]
        res = (logits, S04n, S08n, torch.clamp(E04p * 0.97 + 1.0, max=50.0), E08n)
        if self.main is not None:
            res = res + self._fuse08(Sp, Ep, bp, T, dtv)
        return res + (T,)


class EngineRunner:
    """A TensorRT engine on torch CUDA tensors, enqueued on the current torch stream (no host sync).  Outputs
    alternate between two buffer sets, so a state output can be fed back as the next step's input."""

    def __init__(self, path: Path, n_buf: int = 2):
        import tensorrt as trt

        self.trt = trt
        self.rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = self.rt.deserialize_cuda_engine(Path(path).read_bytes())
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.dtypes = {n: self._dtype(self.engine.get_tensor_dtype(n)) for n in names}
        self.shapes = {n: tuple(self.engine.get_tensor_shape(n)) for n in names}
        outs = [n for n in names if n not in self.inputs]
        self.bufs = [{n: torch.empty(self.shapes[n], dtype=self.dtypes[n], device="cuda") for n in outs}
                     for _ in range(n_buf)]
        self.k = 0
        self._keep = []

    def _dtype(self, d):
        t = self.trt
        return {t.float32: torch.float32, t.float16: torch.float16, t.int32: torch.int32, t.bool: torch.bool,
                t.int64: torch.int64, t.bfloat16: torch.bfloat16}[d]

    def __call__(self, stream: torch.cuda.Stream | None = None, **inputs) -> dict:
        outs = self.bufs[self.k]
        self.k = (self.k + 1) % len(self.bufs)
        keep = []
        for n in self.inputs:
            x = inputs[n]
            if x.dtype != self.dtypes[n] or not x.is_contiguous():
                x = x.to(self.dtypes[n]).contiguous()
            assert tuple(x.shape) == self.shapes[n], (n, tuple(x.shape), self.shapes[n])
            keep.append(x)
            self.ctx.set_tensor_address(n, x.data_ptr())
        for n, y in outs.items():
            self.ctx.set_tensor_address(n, y.data_ptr())
        if stream is not None:               # the conversions above ran on the current stream
            stream.wait_stream(torch.cuda.current_stream())
        s = stream or torch.cuda.current_stream()
        self.ctx.execute_async_v3(s.cuda_stream)
        self._keep = keep                    # inputs converted here live until the next call
        return outs


class TRTBlendMapper(BlendMapper):
    """BlendMapper.step through the two engines.  The PyTorch parts stay loaded for the rig compilation (geometry and
    descriptor embeddings, once per rig) and for the interface (m1, blend, w)."""

    def __init__(self, blend: BlendMapper, engine_dir: Path | None, parallel: bool = False, runners=None,
                 meta: dict | None = None):
        """runners/meta: run other callables with the EngineRunner interface instead (the exactness check)."""
        super().__init__(blend.single, blend.recurrent, blend.blend)
        self.w = blend.w.clone()                    # the distance weights, on the device of the loaded blend
        if runners is None:
            meta = json.loads((Path(engine_dir) / "engines.json").read_text())
            self.rec = EngineRunner(Path(engine_dir) / meta["recurrent"])
            self.one = EngineRunner(Path(engine_dir) / meta["single"])
        else:
            self.rec, self.one = runners
        self.meta = meta
        self.main = meta["main"]
        self.levels = meta["levels"]
        self.state_names = meta["state_names"]
        self._rig = {}
        self.parallel = parallel
        if parallel:
            self.s_rec, self.s_one = torch.cuda.Stream(), torch.cuda.Stream()

    def rig_compile(self, geo: dict):
        key = id(geo)
        if key not in self._rig:
            main = main_camera(geo["g8"])
            if self.main is not None:
                assert int(main[0]) == self.main, f"main camera {int(main[0])} differs from the engine's {self.main}"
            names = geo_names(self.levels)
            self._rig = {key: (dict(zip(names, rig_inputs(self.recurrent.m1, geo))),
                               dict(zip(names, rig_inputs(self.single, geo))), geo)}   # keep geo alive: id() is the key
        return self._rig[key][:2]

    def step(self, images, rig, state, T_prior, dt, pix_valid=None, geo=None, correct: bool = True):
        assert correct and images.shape[0] == 1, "the engines run one sample with motion correction"
        if geo is None:
            geo = self.m1.geometry(rig, tuple(images.shape[-2:]))
        g_rec, g_one = self.rig_compile(geo)
        img = images[0].float()
        if pix_valid is None:
            pv, pv_on = torch.ones_like(img[:, :1]), torch.zeros(1, device=img.device)
        else:
            pv, pv_on = pix_valid[0].float(), torch.ones(1, device=img.device)
        first = state is None or T_prior is None
        if first:
            state = {n: torch.zeros(self.rec.shapes[n], device=img.device) for n in self.state_names}
            T_prior = torch.eye(3, device=img.device)[None]
        common = {"images": img, "pix_valid": pv, "pv_on": pv_on}
        rec_in = dict(common, **{n: state[n] for n in self.state_names}, T_prior=T_prior.float(),
                      dt=dt.float().view(1), first=torch.full((1,), float(first), device=img.device), **g_rec)
        if self.parallel:
            cur = torch.cuda.current_stream()
            for s in (self.s_rec, self.s_one):
                s.wait_stream(cur)
            o_rec = self.rec(self.s_rec, **rec_in)
            o_one = self.one(self.s_one, **common, **g_one)
            cur.wait_stream(self.s_rec)
            cur.wait_stream(self.s_one)
        else:
            o_rec = self.rec(**rec_in)
            o_one = self.one(**common, **g_one)
        lr, ls = o_rec["logits"], o_one["logits"]
        out = {"logits": mix(ls, lr, self.w, self.blend), "logits_recurrent": lr, "logits_single": ls}
        new = {n: o_rec[f"{n}n"] for n in self.state_names}
        new["T_used"] = o_rec["T_used"]
        return out, new


def export_blend(blend: BlendMapper, geo: dict, img: torch.Tensor, out_dir: Path) -> dict:
    """Export both parts of `blend` to ONNX for the camera set and image size of `img` (1, N, 3, H, W); geo is the
    geometry of one rig of that set (the shapes; the values are inputs).  Returns the engine metadata."""
    from .runtime import export_onnx

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = img.device
    levels = [lv for lv in LEVELS if lv in geo]
    main = int(main_camera(geo["g8"])[0]) if img.shape[1] > 1 and blend.recurrent.main_camera_pose else None
    rec, one = RecurrentIn(blend.recurrent, main).to(dev).eval(), SingleIn(blend.single).to(dev).eval()
    x = img[0].float()
    pv, pv_on = torch.ones_like(x[:, :1]), torch.ones(1, device=dev)
    g_rec, g_one = rig_inputs(blend.recurrent.m1, geo), rig_inputs(blend.single, geo)
    st = blend.recurrent.init_state(1, dev)
    if main is not None:
        st["P08"], st["PE08"] = torch.zeros_like(st["S08"]), torch.zeros_like(st["E08"])
    sn = rec.state_names()
    T = torch.eye(3, device=dev)[None]
    dt, first = torch.full((1,), 0.1, device=dev), torch.zeros(1, device=dev)
    gn = geo_names(levels)
    t0 = time.time()
    export_onnx(rec, (x, pv, pv_on, *[st[n] for n in sn], T, dt, first, *g_rec), out_dir / "recurrent.onnx",
                ["images", "pix_valid", "pv_on"] + sn + ["T_prior", "dt", "first"] + gn,
                ["logits"] + [f"{n}n" for n in sn] + ["T_used"])
    export_onnx(one, (x, pv, pv_on, *g_one), out_dir / "single.onnx", ["images", "pix_valid", "pv_on"] + gn, ["logits"])
    print(f"exported in {time.time() - t0:.0f} s", flush=True)
    return {"main": main, "levels": levels, "state_names": sn, "images": list(x.shape)}
