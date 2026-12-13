#!/usr/bin/env python
"""Probe: per-class logit biases fitted after training (thin and rare classes are under-predicted).

  python scripts/eval/fit_logit_bias.py --ckpt runs/m1_v1/ckpt_best.pt --name m1_v1

The held-out train clips (never the eval split) are split in two halves by clip. Eight biases are fitted on one
half by coordinate ascent on mIoU and tested on the other. Scoring runs at 0.4 m: logits averaged over 2x2 output
cells; label = majority class of the 4x4 GT cells, if more than half of them are seen. This is a decision proxy for
the 0.1 m metric, not a reported result.  Biases are applied in the model through MapperConfig.extra["logit_bias"].
Writes runs/eval/probes/logit_bias_<name>.json.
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


def labels04(codes: torch.Tensor) -> torch.Tensor:
    """codes (B, 1000, 600) uint8 -> (B, 250, 150) long, 255 = ignore."""
    c = codes.long()
    oh = F.one_hot(c.clamp(max=C), C + 1).permute(0, 3, 1, 2).float()             # 255 (unseen) -> channel C
    frac = F.avg_pool2d(oh, 4)
    lab = frac[:, :C].argmax(1)
    return torch.where(frac[:, :C].sum(1) > 0.5, lab, torch.full_like(lab, 255))


def miou(logits: torch.Tensor, lab: torch.Tensor, bias: torch.Tensor) -> tuple[float, list[float]]:
    pred = (logits.float() + bias.view(1, -1, 1)).argmax(1)
    ok = lab != 255
    cm = torch.bincount(lab[ok] * C + pred[ok], minlength=C * C).view(C, C).double()
    tp = cm.diag()
    iou = tp / (cm.sum(0) + cm.sum(1) - tp).clamp_min(1)
    return float(iou[1:].mean()), [float(v) for v in iou]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--frame-stride", type=int, default=30)
    a = ap.parse_args()
    dev = "cuda"
    model, kind = load_checkpoint(str(paths.ROOT / a.ckpt), dev)
    m1 = model.m1 if kind == "m2" else model
    prep = (m1.cfg.extra or {}).get("prep")
    source = (prep or {}).get("source", "")
    _, va = train_val_split(available("train", source=source))
    halves = {"fit": va[0::2], "test": va[1::2]}
    data = {}
    for h, recs in halves.items():
        ds = FrameDataset("train", recs=recs, random_t=False, frames=list(range(0, 201, a.frame_stride)), **pack_args(prep))
        Ls, Ys = [], []
        with torch.no_grad():
            for b in DataLoader(ds, batch_size=4, shuffle=False, num_workers=2):
                x = prepare_eval_rig(b, dev, None, prep)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = m1(x["images"], x["rig"], x["pix_valid"])
                lg = F.avg_pool2d(crop_gt(out["logits"]).float(), 2)                  # (B, 8, 250, 150)
                Ls.append(lg.half().flatten(2))
                Ys.append(labels04(x["codes"]).flatten(1))
        data[h] = (torch.cat(Ls).permute(1, 0, 2).reshape(C, -1)[None], torch.cat(Ys).reshape(1, -1))
    fit_L, fit_Y = data["fit"]
    test_L, test_Y = data["test"]
    bias = torch.zeros(C, device=dev)
    base_fit, _ = miou(fit_L, fit_Y, bias)
    base_test, iou_base = miou(test_L, test_Y, bias)
    grid = torch.linspace(-1.5, 3.0, 19).tolist()
    best = base_fit
    for _ in range(2):
        for c in range(1, C):
            for v in grid:
                trial = bias.clone()
                trial[c] = v
                m, _ = miou(fit_L, fit_Y, trial)
                if m > best + 1e-5:
                    best, bias = m, trial
    tuned_test, iou_tuned = miou(test_L, test_Y, bias)
    res = {"ckpt": a.ckpt, "name": a.name, "proxy": "0.4 m", "bias": bias.tolist(),
           "fit": {"base": base_fit, "tuned": best}, "test": {"base": base_test, "tuned": tuned_test},
           "test_iou_base": iou_base, "test_iou_tuned": iou_tuned,
           "frames": {h: int(d[1].numel() // (250 * 150)) for h, d in data.items()}}
    od = paths.RUNS / "eval" / "probes"
    od.mkdir(parents=True, exist_ok=True)
    (od / f"logit_bias_{a.name}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("bias", "fit", "test", "frames")}))


if __name__ == "__main__":
    main()
