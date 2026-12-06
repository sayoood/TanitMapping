#!/usr/bin/env python
"""Time the phases of a training step (prepare, forward, backward) per camera count, optionally with a compiled
BEV network.  Usage: bench_step.py [--compile] [--bs 8]"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap.data.batch import AugConfig, prepare  # noqa: E402
from tanitmap.data.datasets import FrameDataset, available  # noqa: E402
from tanitmap.models.mapper import Mapper, MapperConfig, crop_gt  # noqa: E402
from tanitmap.train.losses import DEFAULT_CLASS_W, map_loss  # noqa: E402


def sync():
    torch.cuda.synchronize()
    return time.time()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--channels-last", action="store_true")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    dev = "cuda"
    ds = FrameDataset("train", recs=available("train")[:50])
    b = torch.utils.data.default_collate([ds[i] for i in range(a.bs)])
    model = Mapper(MapperConfig()).to(dev).train()
    if a.channels_last:
        model = model.to(memory_format=torch.channels_last)
    print("params M", sum(p.numel() for p in model.parameters()) / 1e6, flush=True)
    if a.compile:
        model.bev = torch.compile(model.bev)
    cw = torch.tensor(DEFAULT_CLASS_W, device=dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    gen = torch.Generator().manual_seed(0)
    for nv, pv in [((1, 0, 0), 0.0), ((1, 0, 0), 1.0), ((0, 1, 0), 1.0), ((0, 0, 1), 1.0)]:
        ts = []
        for r in range(a.reps + 1):
            t0 = sync()
            x = prepare(b, dev, train=True, aug=AugConfig(p_virtual=pv, nv_probs=nv, widths=(768,)), gen=gen)
            t1 = sync()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x["images"], x["rig"], x["pix_valid"])
            t2 = sync()
            L = map_loss(crop_gt(out["logits"]), crop_gt(out["cov_logit"]), x["frac"], x["seen"], cw)
            opt.zero_grad()
            L["loss"].backward()
            opt.step()
            t3 = sync()
            if r > 0:
                ts.append((t1 - t0, t2 - t1, t3 - t2))
        m = [sum(t[i] for t in ts) / len(ts) * 1e3 for i in range(3)]
        print(f"cams={x['images'].shape[1]} img={tuple(x['images'].shape[-2:])} prepare {m[0]:.0f} ms  fwd {m[1]:.0f} ms"
              f"  bwd+opt {m[2]:.0f} ms  total {sum(m):.0f} ms  peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB",
              flush=True)


if __name__ == "__main__":
    main()
