#!/usr/bin/env python
"""Temperature scaling of the Mode-1 class probabilities, fitted on held-out train clips (never the eval split).

  python scripts/eval/fit_temperature.py --ckpt runs/m1_v1/ckpt_best.pt --name m1_v1 [--write runs/m1_v1_T]

One scalar T divides the logits (argmax unchanged, so IoU is unchanged).  Mode 3 weighs each observation by its
confidence and pools log-probabilities, so over-confident inputs dominate the fused map; calibrated inputs make
that pooling meaningful.  The held-out clips are split in two halves by clip: T is fitted on one half (NLL on seen
0.2 m cells, label = majority of the 2x2 GT cells) and NLL / ECE are reported on the other.  --write copies the
checkpoint with MapperConfig.extra["temperature"] = T (applied in Mapper.forward).  Writes
runs/eval/probes/temperature_<name>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap import paths  # noqa: E402
from tanitmap.data.batch import prepare_eval_rig  # noqa: E402
from tanitmap.data.datasets import FrameDataset, available, pack_args, train_val_split  # noqa: E402
from tanitmap.eval.runner import load_checkpoint  # noqa: E402
from tanitmap.models.mapper import crop_gt  # noqa: E402

C = 8


def labels02(codes: torch.Tensor) -> torch.Tensor:
    """codes (B, 1000, 600) uint8 -> (B, 500, 300) long, 255 = ignore (less than half of the 2x2 cells seen)."""
    c = codes.long()
    oh = F.one_hot(c.clamp(max=C), C + 1).permute(0, 3, 1, 2).float()
    frac = F.avg_pool2d(oh, 2)
    lab = frac[:, :C].argmax(1)
    return torch.where(frac[:, :C].sum(1) > 0.5, lab, torch.full_like(lab, 255))


def stats(L: torch.Tensor, Y: torch.Tensor, T: float, n_bins: int = 15) -> dict:
    """L (N, C) logits, Y (N,) labels -> NLL and ECE at temperature T."""
    logp = F.log_softmax(L.float() / T, 1)
    nll = float(-logp.gather(1, Y[:, None]).mean())
    conf, pred = logp.exp().max(1)
    acc = (pred == Y).float()
    b = (conf * n_bins).long().clamp(0, n_bins - 1)
    cnt = torch.bincount(b, minlength=n_bins).float()
    sc = torch.bincount(b, weights=conf, minlength=n_bins)
    sa = torch.bincount(b, weights=acc, minlength=n_bins)
    ece = float((sa - sc).abs().sum() / cnt.sum())
    return {"T": T, "nll": nll, "ece": ece, "acc": float(acc.mean()), "conf": float(conf.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--frame-stride", type=int, default=40)
    ap.add_argument("--write", default="", help="run directory for a copy of the checkpoint with the temperature")
    a = ap.parse_args()
    dev = "cuda"
    model, kind = load_checkpoint(str(paths.ROOT / a.ckpt), dev)
    if kind != "m1":
        raise SystemExit("temperature scaling is fitted on a Mode-1 checkpoint")
    prep = (model.cfg.extra or {}).get("prep")
    source = (prep or {}).get("source", "")
    _, va = train_val_split(available("train", source=source))
    data = {}
    for h, recs in {"fit": va[0::2], "test": va[1::2]}.items():
        ds = FrameDataset("train", recs=recs, random_t=False, frames=list(range(0, 201, a.frame_stride)), **pack_args(prep))
        Ls, Ys = [], []
        with torch.no_grad():
            for b in DataLoader(ds, batch_size=4, shuffle=False, num_workers=2):
                x = prepare_eval_rig(b, dev, None, prep)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(x["images"], x["rig"], x["pix_valid"])
                lg = crop_gt(out["logits"]).float()[..., ::2, ::2]          # every other cell: 250 x 150
                y = labels02(x["codes"])[..., ::2, ::2]
                ok = y != 255
                Ls.append(lg.permute(0, 2, 3, 1)[ok].half())
                Ys.append(y[ok])
        data[h] = (torch.cat(Ls), torch.cat(Ys))
    Lf, Yf = data["fit"]
    logT = torch.zeros(1, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.5, max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(Lf.float() / logT.exp(), Yf)
        loss.backward()
        return loss

    opt.step(closure)
    T = float(logT.detach().exp())
    Lt, Yt = data["test"]
    res = {"ckpt": a.ckpt, "name": a.name, "T": T, "cells": {h: int(d[1].numel()) for h, d in data.items()},
           "test_before": stats(Lt, Yt, 1.0), "test_after": stats(Lt, Yt, T)}
    od = paths.RUNS / "eval" / "probes"
    od.mkdir(parents=True, exist_ok=True)
    (od / f"temperature_{a.name}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
    if a.write:
        sd = torch.load(paths.ROOT / a.ckpt, map_location="cpu", weights_only=False)
        sd["cfg"]["extra"] = {**(sd["cfg"].get("extra") or {}), "temperature": T}
        d = paths.ROOT / a.write
        d.mkdir(parents=True, exist_ok=True)
        torch.save({k: sd[k] for k in ("ema", "cfg") if k in sd}, d / "ckpt_best.pt")
        print("wrote", d / "ckpt_best.pt")


if __name__ == "__main__":
    main()
