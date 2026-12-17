#!/usr/bin/env python
"""Build and check the TensorRT engines of a combined map (tanitmap/deploy/blend_trt.py).

  python scripts/eval/build_blend_trt.py --ckpt runs/blend_v3/ckpt_best.pt --out runs/deploy/blend_v3 \
      [--stages torch,export,build,check,time] [--clips 3] [--frames 60]

torch   the engine graphs run in PyTorch FP32 against BlendMapper.step in FP32 on real frames: the rewrite must be exact
export  ONNX of both parts and engines.json (camera set and image size of the model's own data preparation)
build   FP16 engines, coordinate layers in FP32 (blend_trt.FP32_SCOPES), the memory update in BF16 (BF16_SCOPES)
check   engines against BlendMapper.step as the suites run it (bf16 autocast) and in FP32, on --clips test clips:
        agreement of the class maps, probability differences, mIoU of each chain
time    per-frame time on the same 60 frames as the eager timing (model step only, median after 15 frames): eager,
        engines one after the other, engines on two streams; and each engine alone
Writes <out>/checks.json.  Run with the GPU otherwise idle.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap import paths  # noqa: E402
from tanitmap.data import corpus  # noqa: E402
from tanitmap.data.batch import prepare_eval_rig  # noqa: E402
from tanitmap.data.datasets import FrameDataset, available, pack_args  # noqa: E402
from tanitmap.deploy import blend_trt as BT  # noqa: E402
from tanitmap.deploy.runtime import build_engine  # noqa: E402
from tanitmap.eval.metrics import SegAccumulator, upsample_to_fine  # noqa: E402
from tanitmap.eval.runner import load_checkpoint  # noqa: E402
from tanitmap.geometry.bev import se2_from_se3  # noqa: E402
from tanitmap.models.mapper import crop_gt  # noqa: E402

DEV = "cuda"


class TorchRunner:
    """The engine graphs in PyTorch, with the EngineRunner interface (for the exactness check)."""

    def __init__(self, module, in_names, out_names, shapes):
        self.m, self.inputs, self.outs, self.shapes = module, in_names, out_names, shapes

    def __call__(self, stream=None, **inputs):
        with torch.no_grad():
            o = self.m(*[inputs[n] for n in self.inputs])
        return dict(zip(self.outs, o if isinstance(o, tuple) else (o,)))


def test_clips(prep, n):
    second = (prep or {}).get("second", "")
    cam2, pack2 = second.split(".") if second else ("", "")
    recs = [r for r in available("eval") if r.frames_path(corpus.FRONT, (prep or {}).get("source", "")).exists()
            and (not cam2 or r.frames_path(cam2, pack2).exists())]
    return recs[:: max(1, len(recs) // n)][:n]


def frames(rec, prep, n):
    ds = FrameDataset(rec.split, recs=[rec], random_t=False, frames=list(range(n)), **pack_args(prep))
    for b in DataLoader(ds, batch_size=1, num_workers=2):
        yield b, prepare_eval_rig(b, DEV, None, prep)


def drive(models: dict, rec, prep, n, autocast: dict, keep_logits=False):
    """Run every model over the first n frames of rec with the true odometry; per model: SegAccumulator, the blend
    probabilities on the GT window per frame (half), and the corrected motions."""
    st = {k: None for k in models}
    acc = {k: SegAccumulator(device=DEV) for k in models}
    probs = {k: [] for k in models}
    Tus = {k: [] for k in models}
    geo, prev_T, prev_t = None, None, None
    with torch.no_grad():
        for b, x in frames(rec, prep, n):
            m1 = next(iter(models.values())).m1
            if geo is None:
                geo = m1.geometry(x["rig"], tuple(x["images"].shape[-2:]))
            T = se2_from_se3(b["pose"].double().to(DEV))[0]
            t = float(b["t_us"][0])
            for k, model in models.items():
                if st[k] is None:
                    Tp, dt = None, torch.zeros(1, device=DEV)
                else:
                    Tp = (torch.linalg.inv(T) @ prev_T).float()[None]
                    dt = torch.tensor([(t - prev_t) / 1e6], device=DEV)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast[k]):
                    o, s = model.step(x["images"], x["rig"], st[k], Tp, dt, x["pix_valid"], geo=geo, correct=True)
                st[k] = s
                p = torch.softmax(crop_gt(o["logits"]).float(), 1)
                acc[k].add(upsample_to_fine(p), x["codes"])
                probs[k].append(p.half())
                Tus[k].append(s["T_used"][0].double().clone())
            prev_T, prev_t = T, t
    return acc, probs, Tus


def compare(probs, Tus, a, b):
    pa, pb = torch.cat(probs[a]).float(), torch.cat(probs[b]).float()
    agree = float((pa.argmax(1) == pb.argmax(1)).float().mean())
    dp = (pa - pb).abs()
    dT = torch.stack([(x - y)[:2, 2].norm() for x, y in zip(Tus[a][1:], Tus[b][1:])]) if len(Tus[a]) > 1 else None
    return {"argmax_agreement": agree, "mean_abs_dp": float(dp.mean()), "max_abs_dp": float(dp.max()),
            "max_dT_m": float(dT.max()) if dT is not None else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/blend_v3/ckpt_best.pt")
    ap.add_argument("--out", default="runs/deploy/blend_v3")
    ap.add_argument("--stages", default="torch,export,build,check,time")
    ap.add_argument("--clips", type=int, default=3)
    ap.add_argument("--frames", type=int, default=60)
    a = ap.parse_args()
    stages = a.stages.split(",")
    out = paths.ROOT / a.out if not a.out.startswith("/") else Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = str(paths.ROOT / a.ckpt) if not a.ckpt.startswith("/") else a.ckpt
    torch.backends.cudnn.benchmark = True
    blend, kind = load_checkpoint(ckpt, DEV)
    assert isinstance(blend, BT.BlendMapper), "not a blend checkpoint"
    prep = (blend.m1.cfg.extra or {}).get("prep")
    print("exact_geometry", (blend.m1.cfg.extra or {}).get("exact_geometry"), "prep", prep, flush=True)
    clips = test_clips(prep, a.clips)
    rec0 = clips[0]
    b0, x0 = next(frames(rec0, prep, 1))
    geo0 = blend.m1.geometry(x0["rig"], tuple(x0["images"].shape[-2:]))
    checks_p = out / "checks.json"
    checks = json.loads(checks_p.read_text()) if checks_p.exists() else {}
    checks["clips"] = [r.sha12 for r in clips]

    if "torch" in stages:          # the rewrite, in FP32 on both sides
        levels = [lv for lv in BT.LEVELS if lv in geo0]
        main = int(BT.main_camera(geo0["g8"])[0]) if x0["images"].shape[1] > 1 else None
        rec_m, one_m = BT.RecurrentIn(blend.recurrent, main).to(DEV).eval(), BT.SingleIn(blend.single).to(DEV).eval()
        sn = rec_m.state_names()
        st0 = blend.recurrent.init_state(1, DEV)
        shapes = {n: tuple(st0["S08" if n == "P08" else "E08" if n == "PE08" else n].shape) for n in sn}
        gn = BT.geo_names(levels)
        runners = (TorchRunner(rec_m, ["images", "pix_valid", "pv_on"] + sn + ["T_prior", "dt", "first"] + gn,
                               ["logits"] + [f"{n}n" for n in sn] + ["T_used"], shapes),
                   TorchRunner(one_m, ["images", "pix_valid", "pv_on"] + gn, ["logits"], {}))
        tw = BT.TRTBlendMapper(blend, None, runners=runners,
                               meta={"main": main, "levels": levels, "state_names": sn})
        res = {}
        for rec in clips[:1]:
            acc, probs, Tus = drive({"eager_fp32": blend, "graph_fp32": tw}, rec, prep, min(a.frames, 30),
                                    {"eager_fp32": False, "graph_fp32": False})
            res[rec.sha12] = compare(probs, Tus, "eager_fp32", "graph_fp32")
            res[rec.sha12].update({k: acc[k].summary()["mIoU"] for k in acc})
        print("torch graph vs eager (FP32):", json.dumps(res), flush=True)
        checks["torch_fp32"] = res
        del tw, runners, rec_m, one_m
        torch.cuda.empty_cache()

    if "export" in stages:
        meta = BT.export_blend(blend, geo0, x0["images"], out)
        meta.update({"recurrent": "recurrent.engine", "single": "single.engine", "ckpt": a.ckpt,
                     "fp32_scopes": list(BT.FP32_SCOPES), "bf16_scopes_recurrent": list(BT.BF16_SCOPES)})
        (out / "engines.json").write_text(json.dumps(meta, indent=1))
        print("meta", meta, flush=True)

    if "build" in stages:
        for part in ("recurrent", "single"):
            build_engine(out / f"{part}.onnx", out / f"{part}.engine", fp16=True, fp32_scopes=BT.FP32_SCOPES,
                         bf16_scopes=BT.BF16_SCOPES if part == "recurrent" else ())
        checks["engine_MB"] = {p: (out / f"{p}.engine").stat().st_size / 1e6 for p in ("recurrent", "single")}

    if "check" in stages:
        tw = BT.TRTBlendMapper(blend, out)
        res = {}
        for rec in clips:
            acc, probs, Tus = drive({"eager_bf16": blend, "eager_fp32": blend, "trt": tw}, rec, prep, a.frames,
                                    {"eager_bf16": True, "eager_fp32": False, "trt": False})
            r = {f"{x}_vs_{y}": compare(probs, Tus, x, y) for x, y in
                 (("eager_bf16", "trt"), ("eager_bf16", "eager_fp32"), ("eager_fp32", "trt"))}
            r["mIoU"] = {k: acc[k].summary()["mIoU"] for k in acc}
            res[rec.sha12] = r
            print(rec.sha12, json.dumps(r), flush=True)
        checks["trt"] = res
        del tw
        torch.cuda.empty_cache()

    if "time" in stages:
        res = {}
        for name, model in (("eager_bf16", blend), ("trt_sequential", BT.TRTBlendMapper(blend, out)),
                            ("trt_parallel", BT.TRTBlendMapper(blend, out, parallel=True))):
            ts, st, geo = [], None, None
            with torch.no_grad():
                for b, x in frames(rec0, prep, 60):
                    if geo is None:
                        geo = blend.m1.geometry(x["rig"], tuple(x["images"].shape[-2:]))
                    T = None if st is None else torch.eye(3, device=DEV)[None]
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=name == "eager_bf16"):
                        o, st = model.step(x["images"], x["rig"], st, T, torch.full((1,), 0.1, device=DEV),
                                           x["pix_valid"], geo=geo, correct=True)
                    torch.cuda.synchronize()
                    ts.append(time.perf_counter() - t0)
            ts = sorted(ts[15:])
            res[name] = {"median_ms": 1e3 * ts[len(ts) // 2], "p95_ms": 1e3 * ts[int(0.95 * len(ts))]}
            print(name, json.dumps(res[name]), flush=True)
        tw = BT.TRTBlendMapper(blend, out)
        g_rec, g_one = tw.rig_compile(geo0)
        img = x0["images"][0].float()
        common = {"images": img, "pix_valid": torch.ones_like(img[:, :1]), "pv_on": torch.zeros(1, device=DEV)}
        st = {n: torch.zeros(tw.rec.shapes[n], device=DEV) for n in tw.state_names}
        rin = dict(common, **st, T_prior=torch.eye(3, device=DEV)[None], dt=torch.full((1,), 0.1, device=DEV),
                   first=torch.zeros(1, device=DEV), **g_rec)
        for name, fn in (("engine_recurrent", lambda: tw.rec(**rin)), ("engine_single", lambda: tw.one(**common, **g_one))):
            for _ in range(10):
                fn()
            torch.cuda.synchronize()
            ts = []
            for _ in range(50):
                t0 = time.perf_counter()
                fn()
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
            res[name] = {"median_ms": 1e3 * float(np.median(ts)), "p95_ms": 1e3 * float(np.percentile(ts, 95))}
            print(name, json.dumps(res[name]), flush=True)
        res["gpu"] = torch.cuda.get_device_name(0)
        checks["time"] = res
    checks_p.write_text(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
