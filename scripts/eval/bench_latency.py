#!/usr/bin/env python
"""Deploy latency / memory benchmark on Thor for 1, 3 and 7 real PhysicalAI-AV cameras.

  python scripts/eval/bench_latency.py [--ckpt runs/m1_v1/ckpt_best.pt] [--name m1_v1] [--no-trt]

Per camera count: Mode-1 eager bf16, Mode-1 TensorRT FP16 (rig-compiled engine), Mode-2 step eager bf16.
Images: 960 x 540 per camera, cut to each camera's geometric ground band (960 x 320).
Writes runs/eval/latency/<name>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap import paths  # noqa: E402
from tanitmap.data import calib, corpus  # noqa: E402
from tanitmap.deploy.runtime import DeployM1, DeployM2, TRTRunner, build_engine, export_onnx  # noqa: E402
from tanitmap.geometry.virtual import crop_rows, roi_top  # noqa: E402
from tanitmap.models.mapper import Mapper, MapperConfig  # noqa: E402
from tanitmap.models.temporal import TemporalMapper  # noqa: E402

SETS = {1: [corpus.FRONT],
        3: [corpus.FRONT, "camera_cross_left_120fov", "camera_cross_right_120fov"],
        7: corpus.CAMERAS_PAI}
H_CROP = 320


def rig_for(clip_id: str, cams: list[str], dev="cuda") -> dict:
    arrs = [calib.cam_arrays(clip_id, c, 0.5) for c in cams]
    r = {k: torch.stack([torch.as_tensor(a[k]) for a in arrs])[None].to(dev) for k in arrs[0]}
    r = {k: (v.long() if k == "kind" else v.float()) for k, v in r.items()}
    top = roi_top(r).clamp(max=540 - H_CROP).round()
    return crop_rows(r, top, H_CROP)


def timeit(fn, reps=30, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1e3)
    return {"p50_ms": float(np.percentile(ts, 50)), "p95_ms": float(np.percentile(ts, 95)),
            "mean_ms": float(np.mean(ts))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--name", default="")
    ap.add_argument("--no-trt", action="store_true")
    ap.add_argument("--cams", default="1,3,7")
    a = ap.parse_args()
    dev = "cuda"
    torch.backends.cudnn.benchmark = True
    cfg = MapperConfig()
    m = Mapper(cfg)
    m2_state = None
    if a.ckpt:
        sd = torch.load(paths.ROOT / a.ckpt if not a.ckpt.startswith("/") else a.ckpt, map_location="cpu",
                        weights_only=False)
        w = sd.get("ema", sd.get("model"))
        if any(k.startswith("m1.") for k in w):
            m2_state = w
            m.load_state_dict({k[3:]: v for k, v in w.items() if k.startswith("m1.")})
        else:
            m.load_state_dict(w)
    m = m.to(dev).eval()
    tm = TemporalMapper(m).to(dev).eval()
    if m2_state:
        tm.load_state_dict(m2_state)
    clip = corpus.by_split("eval")[0].clip_id
    name = a.name or (Path(a.ckpt).parent.name if a.ckpt else "untrained")
    out = {"name": name, "ckpt": a.ckpt, "device": torch.cuda.get_device_name(0), "image": [960, H_CROP],
           "time": time.time(), "results": {}}
    for n in [int(x) for x in a.cams.split(",")]:
        rig = rig_for(clip, SETS[n])
        imgs = torch.rand(1, n, 3, H_CROP, 960, device=dev)
        res = {"cameras": SETS[n]}
        with torch.no_grad():
            geo = m.geometry(rig, (H_CROP, 960))
            t0 = time.perf_counter()
            m.geometry(rig, (H_CROP, 960))
            torch.cuda.synchronize()
            res["rig_compile_ms"] = (time.perf_counter() - t0) * 1e3

            def f_eager():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    m(imgs, rig, None, geo)
            torch.cuda.reset_peak_memory_stats()
            res["m1_eager_bf16"] = timeit(f_eager)
            res["m1_eager_bf16"]["peak_GB"] = torch.cuda.max_memory_allocated() / 1e9

            state = {"s": None}
            T = torch.eye(3, device=dev)[None]
            dt = torch.tensor([0.1], device=dev)

            def f_m2():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, st = tm.step(imgs, rig, state["s"], T if state["s"] is not None else None, dt, None, geo)
                state["s"] = st
            torch.cuda.reset_peak_memory_stats()
            res["m2_eager_bf16"] = timeit(f_m2)
            res["m2_eager_bf16"]["peak_GB"] = torch.cuda.max_memory_allocated() / 1e9
        if not a.no_trt:
            try:
                dm = DeployM1(m, rig, (H_CROP, 960)).to(dev).eval()
                d = paths.RUNS / "deploy" / name
                onnx_p = d / f"m1_{n}cam.onnx"
                eng_p = d / f"m1_{n}cam_fp16.engine"
                with torch.no_grad():
                    export_onnx(dm, (imgs[0],), onnx_p, ["images"], ["logits"])
                build_engine(onnx_p, eng_p, fp16=True)
                runner = TRTRunner(eng_p)
                x = imgs[0].contiguous()
                res["m1_trt_fp16"] = timeit(lambda: runner(images=x))
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    ref = dm(x).float()
                got = runner(images=x)["logits"].float()
                res["m1_trt_fp16"]["max_abs_diff_vs_torch"] = float((ref - got).abs().max())
                res["m1_trt_fp16"]["argmax_agreement"] = float((ref.argmax(1) == got.argmax(1)).float().mean())
                res["m1_trt_fp16"]["engine_MB"] = eng_p.stat().st_size / 1e6
            except Exception as e:  # keep the eager numbers even if export fails
                res["m1_trt_fp16"] = {"error": repr(e)[:500]}
            try:                     # Mode 2: one recurrent step with a realistic (warmed-up) state
                dm2 = DeployM2(tm, rig, (H_CROP, 960)).to(dev).eval()
                st = {k: v.float().contiguous() for k, v in state["s"].items() if k in ("S04", "S08", "E04", "E08")}
                Tp = torch.tensor([[[1.0, -0.01, 1.0], [0.01, 1.0, 0.02], [0.0, 0.0, 1.0]]], device=dev)
                dtt = torch.tensor([0.1], device=dev)
                args2 = (imgs[0].contiguous(), st["S04"], st["S08"], st["E04"], st["E08"], Tp, dtt)
                names = ["images", "S04", "S08", "E04", "E08", "T_prior", "dt"]
                onnx2 = d / f"m2_{n}cam.onnx"
                eng2 = d / f"m2_{n}cam_fp16.engine"
                export_onnx(dm2, args2, onnx2, names, ["logits", "S04n", "S08n", "E04n", "E08n", "T_used"])
                build_engine(onnx2, eng2, fp16=True)
                r2 = TRTRunner(eng2)
                feed = dict(zip(names, args2))
                res["m2_trt_fp16"] = timeit(lambda: r2(**feed))
                with torch.no_grad():
                    ref2 = dm2(*args2)[0].float()
                got2 = r2(**feed)["logits"].float()
                res["m2_trt_fp16"]["argmax_agreement"] = float((ref2.argmax(1) == got2.argmax(1)).float().mean())
                res["m2_trt_fp16"]["engine_MB"] = eng2.stat().st_size / 1e6
            except Exception as e:
                res["m2_trt_fp16"] = {"error": repr(e)[:500]}
        out["results"][str(n)] = res
        print(n, json.dumps({k: v for k, v in res.items() if k != "cameras"}), flush=True)
    od = paths.RUNS / "eval" / "latency"
    od.mkdir(parents=True, exist_ok=True)
    (od / f"{name}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
