#!/usr/bin/env python
"""Run an evaluation suite on a checkpoint.

  python scripts/eval/run_eval.py --suite core --ckpt runs/m1_v1/ckpt_best.pt [--name m1_v1] [--max-clips 5]

Writes runs/eval/<suite>/<name>/results.json (+ preds/ for suites with save_preds) and appends a row to
runs/eval/registry.jsonl.  Progress goes to runs/eval/<suite>/<name>/progress.json for the UI.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap import paths  # noqa: E402
from tanitmap.eval.metrics import iou_table  # noqa: E402
from tanitmap.eval.runner import EVAL_ROOT, run_suite  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--override", default="", help="JSON dict merged into the suite definition")
    ap.add_argument("--trt", default="", help="blend checkpoints: run through the TensorRT engines in this directory "
                                               "(scripts/eval/build_blend_trt.py)")
    ap.add_argument("--trt-parallel", action="store_true", help="run the two engines on two CUDA streams")
    a = ap.parse_args()
    wrap = None
    if a.trt:
        from tanitmap.deploy.blend_trt import TRTBlendMapper

        trt_dir = a.trt if a.trt.startswith("/") else str(paths.ROOT / a.trt)
        wrap = lambda model: TRTBlendMapper(model, Path(trt_dir), parallel=a.trt_parallel)  # noqa: E731
    ckpt = a.ckpt if a.ckpt.startswith("/") else str(paths.ROOT / a.ckpt)
    name = a.name or Path(ckpt).parent.name
    pdir = EVAL_ROOT / a.suite / name
    pdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def progress(i, n):
        (pdir / "progress.json").write_text(json.dumps({"kind": "eval", "step": i, "total": n, "status": "running",
                                                        "elapsed_s": round(time.time() - t0), "updated": time.time()}))

    res = run_suite(a.suite, ckpt, name, a.max_clips, suite_override=json.loads(a.override) if a.override else None,
                    progress=progress, wrap=wrap)
    (pdir / "progress.json").write_text(json.dumps({"kind": "eval", "step": 1, "total": 1, "status": "done",
                                                    "elapsed_s": round(time.time() - t0), "updated": time.time()}))
    for v, vr in res["variants"].items():
        for m, s in vr["modes"].items():
            print(f"[{v}] {m}: mIoU {s['mIoU']:.4f}  img-mIoU {s['imagination']['mIoU']:.4f}  TC {s['temporal']['TC']:.4f}"
                  f"  ECE {s['ece']:.4f}  {s['time_per_frame_ms']:.1f} ms/frame", flush=True)
        print(f"[{v}] GT TC {vr['gt_temporal']['TC']:.4f}", flush=True)
    first = next(iter(res["variants"].values()))
    for m, s in first["modes"].items():
        print(m)
        print(iou_table(s))


if __name__ == "__main__":
    main()
