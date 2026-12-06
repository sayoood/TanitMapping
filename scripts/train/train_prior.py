#!/usr/bin/env python
"""Stage 0: road-structure prior.  A masked BEV autoencoder on ground-truth maps alone.

The BEV network (identical to Mode 1's) receives a GT map degraded the way a camera degrades it -- a field-of-
view wedge, range-dependent sparsity, occlusion shadows behind vehicle-sized blobs, random blocks -- and must
reconstruct the full map.  It learns what roads look like from above (lanes continue, edges pair up, crosswalks
span roads) from 900 k label frames without a single image: the 'imagination' that fills unseen cells.
Its weights initialise Mode 1's BEV network.

  python scripts/train/train_prior.py --run prior --steps 20000 --bs 24
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap.data.datasets import GTFrameDataset  # noqa: E402
from tanitmap.eval.metrics import SegAccumulator, upsample_to_fine  # noqa: E402
from tanitmap.geometry.bev import codes_to_targets  # noqa: E402
from tanitmap.models.bevnet import BEVNet  # noqa: E402
from tanitmap.models.mapper import GRID04, MapperConfig, crop_gt  # noqa: E402
from tanitmap.train.common import EMA, RunDir, cosine_lr  # noqa: E402
from tanitmap.train.losses import map_loss  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_m1 import class_weights  # noqa: E402


class PriorNet(nn.Module):
    """Same BEV network as Mode 1; the two lifted inputs are replaced by projections of the degraded GT map."""

    def __init__(self, cfg: MapperConfig):
        super().__init__()
        self.prior_in04 = nn.Conv2d(10, cfg.c4, 1)
        self.prior_in08 = nn.Conv2d(10, cfg.c8, 1)
        self.bev = BEVNet(cfg.c4, cfg.c8, cfg.dims, cfg.depths, cfg.t_blocks, (GRID04.H, GRID04.W), 32, cfg.n_classes)

    def forward(self, x):
        return self.bev(self.prior_in04(x), self.prior_in08(F.avg_pool2d(x, 2)))


def to_model_grid04(frac04: torch.Tensor) -> torch.Tensor:
    """(B, C, 250, 150) GT window at 0.4 m -> (B, C, 256, 160) model grid (zero padding)."""
    return F.pad(frac04, (5, 5, 0, 6))


@torch.no_grad()
def camera_like_mask(B: int, dev, gen=None) -> torch.Tensor:
    """(B, 1, 256, 160) observation mask on the 0.4 m model grid."""
    def U(lo, hi, *s):
        return torch.rand(*s, generator=gen).to(dev) * (hi - lo) + lo

    xs = (torch.arange(GRID04.H, device=dev) + 0.5) * 0.4
    ys = -32 + (torch.arange(GRID04.W, device=dev) + 0.5) * 0.4
    X, Y = torch.meshgrid(xs, ys, indexing="ij")
    X, Y = X[None], Y[None]
    ax = 2.0
    ang = torch.atan2(Y, X - ax)
    rng = torch.sqrt((X - ax) ** 2 + Y ** 2)
    half = torch.deg2rad(U(30, 70, B, 1, 1))
    yaw = torch.deg2rad(U(-10, 10, B, 1, 1))
    m = (torch.abs(ang - yaw) < half) & (X > ax)
    R = U(30, 90, B, 1, 1)
    blocks = F.interpolate(torch.rand(B, 1, 52, 32, generator=gen).to(dev), size=(GRID04.H, GRID04.W), mode="nearest")[:, 0]
    m &= blocks < torch.exp(-rng / R)
    # occlusion shadows behind vehicle-sized blobs
    for _ in range(4):
        bx, by = U(5, 50, B, 1, 1), U(-10, 10, B, 1, 1)
        bl, bw = U(3, 6, B, 1, 1), U(1.6, 2.6, B, 1, 1)
        a0 = torch.atan2(by, bx - ax)
        da = torch.atan2(bw / 2, torch.sqrt((bx - ax) ** 2 + by ** 2))
        r0 = torch.sqrt((bx - ax) ** 2 + by ** 2) - bl / 2
        on = (torch.rand(B, 1, 1, generator=gen).to(dev) < 0.6)
        m &= ~(on & (torch.abs(ang - a0) < da) & (rng > r0))
    # MAE-style random blocks
    blk = F.interpolate((torch.rand(B, 1, 13, 8, generator=gen) < 0.15).float().to(dev), size=(GRID04.H, GRID04.W),
                        mode="nearest")[:, 0] > 0.5
    m &= ~blk
    keep_all = torch.rand(B, 1, 1, generator=gen).to(dev) < 0.05            # sometimes the full map (identity)
    return (m | keep_all).float()[:, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="prior")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(args.seed)
    cfg = MapperConfig()
    model = PriorNet(cfg).to(dev)
    run = RunDir(args.run, "train_prior", {"args": vars(args), "model": asdict(cfg)})
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.99))
    ema = EMA(model, 0.999)
    object.__setattr__(model, "_fwd", torch.compile(model))
    cw = torch.tensor(class_weights(), device=dev)
    ds = GTFrameDataset("train", stride=2, part="train")              # hold-out clips excluded
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=args.workers, drop_last=True,
                    persistent_workers=True, prefetch_factor=4)
    vds = GTFrameDataset("train", stride=20, part="val")             # selection never touches eval
    vdl = DataLoader(vds, batch_size=args.bs, shuffle=False, num_workers=2)
    gen = torch.Generator().manual_seed(args.seed)
    run.log({"event": "start", "items": len(ds)})
    step, best, agg, t_last = 0, -1.0, {}, time.time()
    while step < args.steps:
        for b in dl:
            if step >= args.steps:
                break
            lr = cosine_lr(step, args.steps, 500, args.lr)
            for g in opt.param_groups:
                g["lr"] = lr
            codes = b["codes"].to(dev)
            if torch.rand(1, generator=gen) < 0.2:
                codes = codes.flip(-1)
            frac, seen = codes_to_targets(codes, 2)                   # 0.2 m targets
            f4, s4 = codes_to_targets(codes, 4)                       # 0.4 m inputs
            m = camera_like_mask(codes.shape[0], dev, gen)
            inp = to_model_grid04(torch.cat([f4 * s4, s4, s4], 1)) * m
            inp = torch.cat([inp[:, :9], m], 1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model._fwd(inp)
            L = map_loss(crop_gt(out["logits"]), crop_gt(out["cov_logit"]), frac, seen, cw)
            opt.zero_grad(set_to_none=True)
            L["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model, step)
            step += 1
            agg["loss"] = agg.get("loss", 0.0) + float(L["loss"])
            agg["n"] = agg.get("n", 0) + 1
            if step % 100 == 0:
                dt = time.time() - t_last
                t_last = time.time()
                run.log({"step": step, "lr": lr, "loss": agg["loss"] / agg["n"], "it_s": 100 / dt})
                run.progress(step, args.steps, loss=agg["loss"] / agg["n"], best_mIoU=best)
                agg = {}
            if step % 2000 == 0 or step == args.steps:
                ema.model.eval()
                acc = SegAccumulator(device=dev)
                acc_full = SegAccumulator(device=dev)
                vg = torch.Generator().manual_seed(123)
                with torch.no_grad():
                    for vb in vdl:
                        codes = vb["codes"].to(dev)
                        f4, s4 = codes_to_targets(codes, 4)
                        mm = camera_like_mask(codes.shape[0], dev, vg)
                        inp = to_model_grid04(torch.cat([f4 * s4, s4, s4], 1)) * mm
                        inp = torch.cat([inp[:, :9], mm], 1)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            out = ema.model(inp)
                        pf = torch.softmax(upsample_to_fine(crop_gt(out["logits"])), 1)
                        acc_full.add(pf, codes)
                        # imagination: cells hidden by the mask only
                        hid = F.interpolate(crop_gt(F.interpolate(mm, scale_factor=2)), scale_factor=2)[:, 0] < 0.5
                        acc.add(pf, torch.where(hid, codes, torch.full_like(codes, 255)))
                s, sf = acc.summary(), acc_full.summary()
                run.log({"step": step, "val": {"mIoU_hidden": s["mIoU"], "mIoU_all": sf["mIoU"], "iou_hidden": s["iou"]}})
                if s["mIoU"] > best:
                    best = s["mIoU"]
                    run.save({"ema": ema.model.state_dict(), "step": step, "cfg": asdict(cfg), "val": sf}, "ckpt_best.pt")
    run.progress(step, args.steps, status="done", best_mIoU=best)


if __name__ == "__main__":
    main()
