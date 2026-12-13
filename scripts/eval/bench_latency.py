#!/usr/bin/env python
"""Deploy latency / memory benchmark on Thor for 1, 3 and 7 real PhysicalAI-AV cameras.

  python scripts/eval/bench_latency.py [--ckpt runs/m1_v1/ckpt_best.pt] [--name m1_v1] [--no-trt]

Per camera count: Mode-1 eager bf16, Mode-1 TensorRT FP16 (rig-compiled engine), Mode-2 step eager bf16.
The model is built from the checkpoint's own configuration (backbone, lifting levels) and fed at its own input
size: W = 960 * in_scale (rounded to 32) per camera, cut to the ground band of W/3 rows (960 x 320 by default;
the stretched band of prep band="stretch" has the same size).  Writes runs/eval/latency/<name>.json.

The GPU is time-shared, so while it runs (engine builds included: TensorRT picks kernels by timing them) the
benchmark pauses this project's other GPU jobs on the host (trainings, evaluations) with SIGSTOP and resumes them
afterwards; a detached guard resumes them even if the benchmark is killed.  --no-pause measures under load.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap import paths  # noqa: E402
from tanitmap.data import calib, corpus  # noqa: E402
from tanitmap.data.batch import CROP_RATIO_REAL, REF_W, r32  # noqa: E402
from tanitmap.deploy.runtime import DeployM1, DeployM2, TRTRunner, build_engine, export_onnx, recorded_rig  # noqa: E402
from tanitmap.models.mapper import Mapper, MapperConfig  # noqa: E402
from tanitmap.models.temporal import TemporalMapper  # noqa: E402

SETS = {1: [corpus.FRONT],
        3: [corpus.FRONT, "camera_cross_left_120fov", "camera_cross_right_120fov"],
        7: corpus.CAMERAS_PAI}
# this project's GPU jobs (the script is argv[1] of a python process; DataLoader workers share the command line)
GPU_JOBS = ("scripts/train/train_", "scripts/eval/run_eval.py", "scripts/eval/fit_logit_bias.py",
            "scripts/eval/choose_m1_combo.py", "scripts/eval/eval_color.py", "tests/test_agnostic_props.py")


def other_gpu_jobs() -> list[int]:
    me, out = os.getpid(), []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit() or int(p.name) == me:
            continue
        try:
            argv = (p / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if len(argv) > 1 and "python" in Path(argv[0].decode(errors="replace")).name and \
                any(argv[1].decode(errors="replace").startswith(s) for s in GPU_JOBS):
            out.append(int(p.name))
    return out


class Pauser:
    """Pauses this project's other GPU jobs (SIGSTOP) and resumes them (SIGCONT).  refresh() also pauses jobs that
    started since; the paused pids are kept in a file that a detached guard reads to resume them once this process
    is gone, however it ends."""

    def __init__(self, enabled: bool):
        self.enabled, self.pids = enabled, []
        self.file = paths.RUNS / "eval" / "latency" / f".paused_{os.getpid()}"
        if enabled:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            self.file.write_text("")
            subprocess.Popen(["bash", "-c", f"while kill -0 {os.getpid()} 2>/dev/null; do sleep 5; done; "
                                            f"kill -CONT $(cat '{self.file}') 2>/dev/null; rm -f '{self.file}'"],
                             start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)

    def refresh(self):
        if not self.enabled:
            return
        new = [p for p in other_gpu_jobs() if p not in self.pids]
        if not new:
            return
        self.pids += new
        self.file.write_text(" ".join(map(str, self.pids)))
        for p in new:
            try:
                os.kill(p, signal.SIGSTOP)
            except ProcessLookupError:
                pass
        print(f"paused {len(new)} GPU-job processes: {' '.join(map(str, new))}", flush=True)
        time.sleep(2)   # let their queued GPU work drain

    def resume(self):
        for p in self.pids:
            try:
                os.kill(p, signal.SIGCONT)
            except ProcessLookupError:
                pass
        if self.pids:
            print(f"resumed {len(self.pids)} GPU-job processes", flush=True)
        self.file.unlink(missing_ok=True)


@contextmanager
def quiet_gpu(enabled: bool):
    global PAUSER
    PAUSER = Pauser(enabled)
    PAUSER.refresh()
    try:
        yield PAUSER
    finally:
        PAUSER.resume()


PAUSER = Pauser(False)


def timeit(fn, reps=30, warm=5):
    PAUSER.refresh()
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
    ap.add_argument("--no-pause", action="store_true", help="do not pause the other GPU jobs (measure under load)")
    a = ap.parse_args()
    with quiet_gpu(not a.no_pause):
        bench(a)


def bench(a):
    dev = "cuda"
    torch.backends.cudnn.benchmark = True
    cfg = MapperConfig()
    sd = None
    if a.ckpt:
        sd = torch.load(paths.ROOT / a.ckpt if not a.ckpt.startswith("/") else a.ckpt, map_location="cpu",
                        weights_only=False)
        if "cfg" in sd:
            cfg = MapperConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in sd["cfg"].items()})
    W = r32(REF_W * float(((cfg.extra or {}).get("prep") or {}).get("in_scale", 1.0)))
    m = Mapper(cfg)
    m2_state = None
    if sd is not None:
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
    out = {"name": name, "ckpt": a.ckpt, "device": torch.cuda.get_device_name(0), "image": [W, r32(W * CROP_RATIO_REAL)],
           "backbone": cfg.backbone, "near02": cfg.near02, "time": time.time(), "results": {}}
    for n in [int(x) for x in a.cams.split(",")]:
        rig, H_CROP = recorded_rig(clip, SETS[n], W)
        imgs = torch.rand(1, n, 3, H_CROP, W, device=dev)
        res = {"cameras": SETS[n]}
        with torch.no_grad():
            geo = m.geometry(rig, (H_CROP, W))
            t0 = time.perf_counter()
            m.geometry(rig, (H_CROP, W))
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
                dm = DeployM1(m, rig, (H_CROP, W)).to(dev).eval()
                d = paths.RUNS / "deploy" / name
                onnx_p = d / f"m1_{n}cam.onnx"
                eng_p = d / f"m1_{n}cam_fp16.engine"
                with torch.no_grad():
                    export_onnx(dm, (imgs[0],), onnx_p, ["images"], ["logits"])
                PAUSER.refresh()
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
                dm2 = DeployM2(tm, rig, (H_CROP, W)).to(dev).eval()
                st = {k: v.float().contiguous() for k, v in state["s"].items() if k in dm2.state_names}
                Tp = torch.tensor([[[1.0, -0.01, 1.0], [0.01, 1.0, 0.02], [0.0, 0.0, 1.0]]], device=dev)
                dtt = torch.tensor([0.1], device=dev)
                args2 = (imgs[0].contiguous(), st["S04"], st["S08"], st["E04"], st["E08"], Tp, dtt)
                names = ["images", "S04", "S08", "E04", "E08", "T_prior", "dt"]
                outs = ["logits", "S04n", "S08n", "E04n", "E08n", "T_used"]
                if dm2.main is not None:                       # several cameras: the main camera's pose memory
                    args2, names, outs = args2 + (st["P08"], st["PE08"]), names + ["P08", "PE08"], outs + ["P08n", "PE08n"]
                onnx2 = d / f"m2_{n}cam.onnx"
                eng2 = d / f"m2_{n}cam_fp16.engine"
                export_onnx(dm2, args2, onnx2, names, outs)
                PAUSER.refresh()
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
    out["paused_jobs"] = len(PAUSER.pids)
    od = paths.RUNS / "eval" / "latency"
    od.mkdir(parents=True, exist_ok=True)
    (od / f"{name}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
