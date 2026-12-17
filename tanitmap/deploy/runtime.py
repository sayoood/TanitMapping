"""Deployment: rig-specialised graphs for TensorRT.

Camera-agnosticism means the WEIGHTS never change; for a given vehicle the calibration is constant, so every
calibration-only quantity is folded into constants once at start-up ("rig compilation", milliseconds):
sampling grids, validity masks, pixel densities and even the geometric-descriptor MLP outputs.  The runtime
graph is then: shared image encoder -> grid_sample -> set pooling -> BEV network.  A new rig (more cameras,
other lenses, other mounting) only needs a new rig compilation and engine build, never retraining.
"""
from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data import calib
from ..data.batch import CROP_RATIO_REAL, REF_W, r32
from ..geometry.virtual import crop_rows, roi_top
from ..models.lifter import GeoLifter, set_pool
from ..models.mapper import Mapper, crop_gt


def recorded_rig(clip_id: str, cams: list[str], W: int = REF_W, dev="cuda") -> tuple[dict, int]:
    """Rig (1, N) of recorded 1920 x 1080 cameras at image width W, cut to the ground band of W/3 rows (the input
    of a model at in_scale W / 960).  Returns the rig and the band height."""
    s = W / 1920
    h_crop = r32(W * CROP_RATIO_REAL)
    arrs = [calib.cam_arrays(clip_id, c, s) for c in cams]
    r = {k: torch.stack([torch.as_tensor(a[k]) for a in arrs])[None].to(dev) for k in arrs[0]}
    r = {k: (v.long() if k == "kind" else v.float()) for k, v in r.items()}
    top = roi_top(r).clamp(max=round(1080 * s) - h_crop).round()
    return crop_rows(r, top, h_crop), h_crop


class FrozenLift(nn.Module):
    """A GeoLifter with all calibration-dependent tensors precomputed for one rig."""

    def __init__(self, lifter: GeoLifter, geo: dict):
        super().__init__()
        self.l = lifter
        B, N, K, P = geo["valid"].shape
        with torch.no_grad():
            emb = lifter.geo(geo["gamma"].flatten(0, 1).float())                       # (N, C+H, K, P)
        self.register_buffer("grid", geo["grid"].flatten(0, 1).float().contiguous())    # (N, K, P, 2)
        self.register_buffer("emb", emb.contiguous())
        self.register_buffer("valid", geo["valid"].contiguous())                        # (1, N, K, P) bool
        self.register_buffer("dens", geo["dens"].float().contiguous())
        self.N, self.K, self.P = N, K, P

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """feat (N, C, h, w) -> (1, C, Hb, Wb)."""
        f = self.l.to_vl(feat)
        s = F.grid_sample(f, self.grid.to(f.dtype), mode="bilinear", padding_mode="zeros", align_corners=False)
        z = (s + self.emb.to(s.dtype)).view(1, self.N, -1, self.K, self.P)
        out = set_pool(z, self.valid, self.l.null, self.l.h, self.dens)
        out = out.to(f.dtype).view(1, -1, self.l.grid.H, self.l.grid.W)
        return self.l.out(out)


class DeployM1(nn.Module):
    """Mode 1 for one fixed rig: images (N, 3, H, W) in [0, 1] -> logits (1, 8, 500, 300) on the GT window."""

    def __init__(self, m: Mapper, rig: dict, img_hw: tuple[int, int]):
        super().__init__()
        self.m = m.eval()
        geo = m.geometry(rig, img_hw)
        self.lift8 = FrozenLift(m.lift8, geo["g8"])
        self.lift4 = FrozenLift(m.lift4, geo["g4"])
        self.lift2 = FrozenLift(m.lift2, geo["g2"]) if "g2" in geo else None

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        f = self.m.backbone(images)
        p8, p4 = self.m.neck(f)
        b08 = self.lift8(p8)
        b04 = self.lift4(p4)
        out = self.m.bev(b04, b08, self.lift2(p4) if self.lift2 is not None else None)
        return crop_gt(out["logits"])


def _se2(d: torch.Tensor) -> torch.Tensor:
    """(B, 3) (dx, dy, dyaw) -> (B, 3, 3), built with stack (exports without scatter)."""
    c, s = torch.cos(d[:, 2]), torch.sin(d[:, 2])
    z, o = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack([c, -s, d[:, 0], s, c, d[:, 1], z, z, o], -1).view(-1, 3, 3)


class DeployM2(nn.Module):
    """One Mode-2 step for a fixed rig, exportable to ONNX / TensorRT.

    inputs : images (N, 3, H, W), S04 (1, c4, 256, 160), S08 (1, c8, 128, 80), E04 (1, 1, 256, 160),
             E08 (1, 1, 128, 80), T_prior (1, 3, 3) previous-rig -> current-rig odometry, dt (1,) seconds
    outputs: logits (1, 8, 500, 300), the new state (S04, S08, E04, E08) and T_used (1, 3, 3)
    Several cameras: the motion correction has its own memory, fed by the main camera only (see models/temporal.py).
    It is one more state pair, P08 and PE08 (shapes of S08 and E08): the last two inputs and the last two outputs.
    Same computation as TemporalMapper.step with correction on; the SE(2) inverse is written in closed form
    (ONNX has no matrix inverse).  The first frame of a drive uses a zero state and T_prior = I: with zero
    memory and zero evidence the warps and the correction cannot change the output, so it equals Mode 1."""

    def __init__(self, tm, rig: dict, img_hw: tuple[int, int]):
        super().__init__()
        from ..models.mapper import GRID04, GRID08
        from ..models.temporal import main_camera, take_camera

        self.tm = tm.eval()
        m = tm.m1
        geo = m.geometry(rig, img_hw)
        self.lift8 = FrozenLift(m.lift8, geo["g8"])
        self.lift4 = FrozenLift(m.lift4, geo["g4"])
        self.lift2 = FrozenLift(m.lift2, geo["g2"]) if "g2" in geo else None
        self.main = None
        if geo["g8"]["valid"].shape[1] > 1 and tm.main_camera_pose:
            i = main_camera(geo["g8"])
            self.main = int(i[0])
            self.lift8_main = FrozenLift(m.lift8, {k: take_camera(v, i) for k, v in geo["g8"].items()})
        self.g04, self.g08 = GRID04, GRID08
        self.register_buffer("c04", GRID04.centers().view(1, -1, 2))
        self.register_buffer("c08", GRID08.centers().view(1, -1, 2))

    def _warp(self, x: torch.Tensor, T: torch.Tensor, grid, centers: torch.Tensor) -> torch.Tensor:
        R, t = T[:, :2, :2].to(x.dtype), T[:, :2, 2].to(x.dtype)
        p = torch.einsum("bji,bnj->bni", R, centers.to(x.dtype) - t[:, None])       # R^T (c - t) = T^-1 c
        g = grid.xy_to_norm(p).view(x.shape[0], grid.H, grid.W, 2)
        return F.grid_sample(x, g, mode="bilinear", padding_mode="zeros", align_corners=False)

    @property
    def state_names(self) -> list[str]:
        return ["S04", "S08", "E04", "E08"] + ([] if self.main is None else ["P08", "PE08"])

    def _fuse08(self, S, E, b, T, dtv):
        c8 = self.tm.c8
        w = self._warp(torch.cat([S, E, torch.ones_like(E)], 1), T, self.g08, self.c08)
        Sp, Ep = w[:, :c8], w[:, c8:c8 + 1] * w[:, -1:]
        S = self.tm.refine08(self.tm.gru08(Sp, b, torch.cat([torch.log1p(Ep), dtv.expand_as(Ep)], 1)))
        return S, torch.clamp(Ep * 0.97 + 1.0, max=50.0)

    def forward(self, images, S04, S08, E04, E08, T_prior, dt, P08=None, PE08=None):
        tm, m = self.tm, self.tm.m1
        f = m.backbone(images)
        p8, p4 = m.neck(f)
        b08 = self.lift8(p8)
        b04 = self.lift4(p4)
        bp, Sp, Ep = (b08, S08, E08) if self.main is None else (self.lift8_main(p8[self.main:self.main + 1]), P08, PE08)
        one04 = torch.ones_like(E04)
        Sw = self._warp(torch.cat([Sp, torch.ones_like(Ep)], 1), T_prior, self.g08, self.c08)
        d, _ = tm.pose(Sw[:, :-1], bp, Sw[:, -1:], dt)
        T = torch.bmm(_se2(d), T_prior)
        w04 = self._warp(torch.cat([S04, E04, one04], 1), T, self.g04, self.c04)
        c4 = tm.c4
        S04p, E04p = w04[:, :c4], w04[:, c4:c4 + 1] * w04[:, -1:]
        dtv = dt.view(-1, 1, 1, 1)
        S08n, E08n = self._fuse08(S08, E08, b08, T, dtv)
        S04n = tm.gru04(S04p, b04, torch.cat([torch.log1p(E04p), dtv.expand_as(E04p)], 1))
        out = m.bev(S04n, S08n, self.lift2(p4) if self.lift2 is not None else None)
        res = (crop_gt(out["logits"]), S04n, S08n, torch.clamp(E04p * 0.97 + 1.0, max=50.0), E08n, T)
        return res if self.main is None else res + self._fuse08(P08, PE08, bp, T, dtv)


def export_onnx(module: nn.Module, example: tuple, path: Path, input_names, output_names, opset: int = 19):
    # opset 19, not 20: GridSample-20 renames mode "bilinear" to "linear", and TensorRT 10.16's ONNX parser runs
    # "linear" as nearest-neighbour sampling (checked against torch.nn.functional.grid_sample: opset 16-19 match to
    # 3e-8, opset 20 equals mode="nearest").  Every lifting and memory warp would sample the nearest pixel.
    path.parent.mkdir(parents=True, exist_ok=True)
    # the fused nn.MultiheadAttention fast path (aten::_native_multi_head_attention) has no ONNX symbolic;
    # the reference path is numerically identical and exports to plain MatMul/Softmax
    # export from a CPU copy: the TorchScript exporter's constant folding mixes devices when a traced graph
    # holds CUDA buffers next to CPU-created constants; the exported graph is device independent anyway
    import copy

    mod = copy.deepcopy(module).cpu().float().eval()
    ex = tuple(e.detach().cpu().float() if e.is_floating_point() else e.detach().cpu() for e in example)   # masks stay bool
    prev = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.no_grad():
            torch.onnx.export(mod, ex, str(path), input_names=input_names, output_names=output_names,
                              opset_version=opset, dynamo=False, do_constant_folding=True)
    finally:
        torch.backends.mha.set_fastpath_enabled(prev)
    return path


def scope_regex(scopes):
    """Module scopes ("/warp08/") -> a regex for TensorRT layer names.  The ONNX exporter names a node after the short
    name of its module and numbers repeated calls of the same module: /warp08/, /warp08_1/, /warp08_2/."""
    import re

    if not scopes:
        return None
    return re.compile("|".join(re.escape(s.rstrip("/")) + r"(_\d+)?/" for s in scopes))


def build_engine(onnx_path: Path, engine_path: Path, fp16: bool = True, workspace_gb: float = 8.0,
                 fp32_scopes: tuple = (), aux_streams: int = -1, bf16: bool = False, bf16_scopes: tuple = ()) -> Path:
    """fp32_scopes: layers whose ONNX node name contains one of these strings (module scopes such as "/warp04/") run
    and output in FP32 under the FP16 flag.  bf16: allow BF16 kernels; bf16_scopes: layers that must run and output
    in BF16 (a model trained under bf16 autocast can depend on that rounding).  aux_streams: TensorRT's auxiliary
    streams for parallel branches (-1: its own choice)."""
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(0)
    parser = trt.OnnxParser(net, logger)
    if not parser.parse(onnx_path.read_bytes()):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("ONNX parse failed: " + " | ".join(errs[:5]))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    if aux_streams >= 0:
        cfg.max_aux_streams = aux_streams
    if fp16:
        cfg.set_flag(trt.BuilderFlag.FP16)
    if bf16 or bf16_scopes:
        cfg.set_flag(trt.BuilderFlag.BF16)
    if fp32_scopes or bf16_scopes:
        cfg.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        floats = (trt.float32, trt.float16, trt.bfloat16)
        n = {"FP32": 0, "BF16": 0}
        re32, re16 = scope_regex(fp32_scopes), scope_regex(bf16_scopes)
        for i in range(net.num_layers):
            L = net.get_layer(i)
            if L.type in (trt.LayerType.CONSTANT, trt.LayerType.SHAPE):
                continue
            want = (trt.float32, "FP32") if re32 and re32.search(L.name) else \
                   (trt.bfloat16, "BF16") if re16 and re16.search(L.name) else None
            if want is None:
                continue
            outs = [L.get_output(j) for j in range(L.num_outputs)]
            if not outs or not all(o.dtype in floats for o in outs):
                continue
            if L.type == trt.LayerType.CAST:
                L.__class__ = trt.ICastLayer
                if L.to_type != want[0]:
                    continue                        # a Cast keeps the type it casts to (TensorRT refuses another)
            L.precision = want[0]
            for j in range(L.num_outputs):
                L.set_output_type(j, want[0])
            n[want[1]] += 1
        print(f"of {net.num_layers} layers: {n['FP32']} kept in FP32 ({', '.join(fp32_scopes)}), {n['BF16']} in BF16 "
              f"({', '.join(bf16_scopes)})", flush=True)
    t = time.time()
    ser = builder.build_serialized_network(net, cfg)
    if ser is None:
        raise RuntimeError("engine build failed")
    engine_path.write_bytes(bytes(ser))
    print(f"engine built in {time.time() - t:.0f} s -> {engine_path}", flush=True)
    return engine_path


class TRTRunner:
    """Run a TensorRT engine on torch CUDA tensors (zero-copy I/O)."""

    def __init__(self, engine_path: Path):
        import tensorrt as trt

        self.trt = trt
        logger = trt.Logger(trt.Logger.WARNING)
        self.rt = trt.Runtime(logger)
        self.engine = self.rt.deserialize_cuda_engine(Path(engine_path).read_bytes())
        self.ctx = self.engine.create_execution_context()
        self.names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.outputs = {}
        for n in self.names:
            if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT:
                shape = tuple(self.ctx.get_tensor_shape(n))
                dt = self._dtype(self.engine.get_tensor_dtype(n))
                self.outputs[n] = torch.empty(shape, dtype=dt, device="cuda")
        self.stream = torch.cuda.Stream()

    def _dtype(self, d):
        t = self.trt
        return {t.float32: torch.float32, t.float16: torch.float16, t.int32: torch.int32, t.bool: torch.bool,
                t.int64: torch.int64, t.bfloat16: torch.bfloat16}[d]

    def __call__(self, **inputs: torch.Tensor) -> dict:
        for n, x in inputs.items():
            self.ctx.set_tensor_address(n, x.contiguous().data_ptr())
        for n, y in self.outputs.items():
            self.ctx.set_tensor_address(n, y.data_ptr())
        self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return self.outputs
