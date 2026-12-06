#!/usr/bin/env python
"""Pick the recipe changes for the combined Mode-1 run from the matched-step experiments.

  python scripts/eval/choose_m1_combo.py --stop 16000      # prints the train_m1.py flags, or "none"

Each experiment run m1x_<name> trained one change on the main LR schedule up to --stop. It is compared on the
held-out train clips (suite 'holdout') with the main run's snapshot at the same step. A change is kept if it
gains more than --min-gain mIoU. The kept changes are composable flags.

Latency guard: changes that make inference dearer (input scale, backbone, the 0.2 m near level) must keep the
deployed system within --budget-ms.  The Mode-2 step (which contains Mode 1) of an untrained model with the
candidate configuration is timed against the base configuration on the recorded front camera, interleaved so
that other work on the GPU affects both alike; the ratio scales the main run's measured TensorRT Mode-2 latency
(runs/eval/latency/<--latency-ref>.json, front camera).  While the prediction exceeds the budget, the kept change
with the smallest gain per unit of added cost is dropped.
The decision is written to runs/eval/holdout/combo_decision.json and explained on stderr; stdout carries only
the flags.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap import paths  # noqa: E402

EXPS = {"m1x_band": "--band stretch",
        "m1x_scale": "--scale-range 0.8,1.25 --virt-widths 768,896,1024",
        "m1x_rare": "--cw-cap 10 --dice-per-frame",
        "m1x_unfreeze": "--freeze-stages 0",
        "m1x_hires": "--in-scale 1.25",
        "m1x_lift02": "--near02 40",
        "m1x_convs": "--backbone dinov3_convnext_small",
        "m1x_1080": "--source b1080 --in-scale 1.25"}


def miou(run: str, stop: int):
    p = paths.RUNS / "eval" / "holdout" / f"{run}_s{stop}" / "results.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())["variants"]["nominal"]["modes"]["m1"]["mIoU"]


def infer_cfg(flags: str):
    """The inference-relevant part of a recipe: (MapperConfig, input width)."""
    from tanitmap.data.batch import REF_W, r32
    from tanitmap.models.mapper import MapperConfig

    tok = flags.split()
    val = {tok[i]: tok[i + 1] for i in range(len(tok) - 1) if tok[i].startswith("--")}
    cfg = MapperConfig(backbone=val.get("--backbone", "dinov3_convnext_tiny"), pretrained=False,
                       near02=float(val.get("--near02", 0.0)))
    return cfg, r32(REF_W * float(val.get("--in-scale", 1.0)))


class StepTimer:
    """Eager bf16 Mode-2 step of untrained models on the recorded front camera; ratios to the base model."""

    def __init__(self, blocks: int = 5, reps: int = 15):
        import torch

        from tanitmap.data import corpus

        self.torch, self.blocks, self.reps = torch, blocks, reps
        self.clip = corpus.by_split("eval")[0].clip_id
        self.front = [corpus.FRONT]
        self.base = self._build("")

    def _build(self, flags: str):
        torch = self.torch
        from tanitmap.deploy.runtime import recorded_rig
        from tanitmap.models.mapper import Mapper
        from tanitmap.models.temporal import TemporalMapper

        cfg, W = infer_cfg(flags)
        m = Mapper(cfg).cuda().eval()
        tm = TemporalMapper(m).cuda().eval()
        rig, h = recorded_rig(self.clip, self.front, W)
        imgs = torch.rand(1, 1, 3, h, W, device="cuda")
        geo = m.geometry(rig, (h, W))
        T = torch.eye(3, device="cuda")[None]
        dt = torch.tensor([0.1], device="cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            _, st = tm.step(imgs, rig, None, None, dt, None, geo)

        def run():
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                tm.step(imgs, rig, st, T, dt, None, geo)
        return run

    def _block(self, fn) -> float:
        import time

        torch = self.torch
        fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(self.reps):
            t = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        return sorted(ts)[len(ts) // 2]

    def ratio(self, flags: str) -> float:
        cand = self._build(flags)
        rs = []
        for _ in range(self.blocks):
            tb = self._block(self.base)
            tc = self._block(cand)
            rs.append(tc / tb)
        del cand
        self.torch.cuda.empty_cache()
        return sorted(rs)[len(rs) // 2]


def ref_latency(name: str) -> tuple[float | None, str]:
    """Measured deploy latency (ms) of the main run on the front camera: Mode-2 TensorRT, else the best other."""
    p = paths.RUNS / "eval" / "latency" / f"{name}.json"
    if not p.exists():
        return None, "missing"
    r = json.loads(p.read_text())["results"].get("1", {})
    for key in ("m2_trt_fp16", "m2_eager_bf16", "m1_trt_fp16", "m1_eager_bf16"):
        if isinstance(r.get(key), dict) and "p50_ms" in r[key]:
            return float(r[key]["p50_ms"]), key
    return None, "no timing"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stop", type=int, default=16000)
    ap.add_argument("--min-gain", type=float, default=0.005)
    ap.add_argument("--budget-ms", type=float, default=100.0, help="deploy latency budget (front camera, Mode 2)")
    ap.add_argument("--latency-ref", default="m2_v1", help="runs/eval/latency/<name>.json of the main run")
    ap.add_argument("--no-latency-guard", action="store_true")
    a = ap.parse_args()
    base = miou("m1_v1", a.stop)
    rows, keep = {}, []
    for run, flags in EXPS.items():
        m = miou(run, a.stop)
        gain = (m - base) if (m is not None and base is not None) else None
        rows[run] = {"mIoU": m, "gain": gain, "flags": flags}
        if gain is not None and gain > a.min_gain:
            keep.append(run)
    guard = {"budget_ms": a.budget_ms, "dropped": []}
    L0, src = ref_latency(a.latency_ref)
    guard.update({"ref": a.latency_ref, "ref_ms": L0, "ref_kind": src})
    costly = [r for r in keep if infer_cfg(EXPS[r]) != infer_cfg("")]
    if keep and costly and L0 is not None and not a.no_latency_guard:
        timer = StepTimer()
        for r in costly:
            rows[r]["cost_ratio"] = timer.ratio(EXPS[r])
        while True:
            flags = " ".join(EXPS[r] for r in keep)
            ratio = timer.ratio(flags) if any(r in costly for r in keep) else 1.0
            pred = L0 * ratio
            guard["steps"] = guard.get("steps", []) + [{"kept": list(keep), "ratio": ratio, "pred_ms": pred}]
            if pred <= a.budget_ms:
                break
            cand = [r for r in keep if r in costly and rows[r]["cost_ratio"] > 1.0]
            if not cand:
                break
            drop = min(cand, key=lambda r: rows[r]["gain"] / max(rows[r]["cost_ratio"] - 1.0, 1e-3))
            keep.remove(drop)
            guard["dropped"].append(drop)
    elif costly and L0 is None:
        guard["note"] = "no reference latency measured: guard not applied"
    flags = " ".join(EXPS[r] for r in keep) or "none"
    dec = {"baseline": {"run": f"m1_v1_s{a.stop}", "mIoU": base}, "experiments": rows, "kept": keep,
           "min_gain": a.min_gain, "latency_guard": guard, "flags": flags}
    out = paths.RUNS / "eval" / "holdout" / "combo_decision.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dec, indent=1))
    print(f"baseline m1_v1@{a.stop}: {base}", file=sys.stderr)
    for r, v in rows.items():
        print(f"  {r:14s} mIoU {v['mIoU']}  gain {v['gain']}  cost x{v.get('cost_ratio', 1.0):.2f}", file=sys.stderr)
    print(f"  latency guard: {json.dumps(guard)}", file=sys.stderr)
    print(flags)


if __name__ == "__main__":
    main()
