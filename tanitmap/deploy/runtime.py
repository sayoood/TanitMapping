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

from ..models.lifter import GeoLifter, set_pool
from ..models.mapper import Mapper, crop_gt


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

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        f = self.m.backbone(images)
        p8, p4 = self.m.neck(f)
        b08 = self.lift8(p8)
        b04 = self.lift4(p4)
        out = self.m.bev(b04, b08)
        return crop_gt(out["logits"])


def export_onnx(module: nn.Module, example: tuple, path: Path, input_names, output_names, opset: int = 20):
    path.parent.mkdir(parents=True, exist_ok=True)
    # the fused nn.MultiheadAttention fast path (aten::_native_multi_head_attention) has no ONNX symbolic;
    # the reference path is numerically identical and exports to plain MatMul/Softmax
    # export from a CPU copy: the TorchScript exporter's constant folding mixes devices when a traced graph
    # holds CUDA buffers next to CPU-created constants; the exported graph is device independent anyway
    import copy

    mod = copy.deepcopy(module).cpu().float().eval()
    ex = tuple(e.detach().cpu().float() for e in example)
    prev = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.no_grad():
            torch.onnx.export(mod, ex, str(path), input_names=input_names, output_names=output_names,
                              opset_version=opset, dynamo=False, do_constant_folding=True)
    finally:
        torch.backends.mha.set_fastpath_enabled(prev)
    return path


def build_engine(onnx_path: Path, engine_path: Path, fp16: bool = True, workspace_gb: float = 8.0) -> Path:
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
    if fp16:
        cfg.set_flag(trt.BuilderFlag.FP16)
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
