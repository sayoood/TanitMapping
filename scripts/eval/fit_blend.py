#!/usr/bin/env python
"""Choose the distance blend of a Mode-1 and a Mode-2 checkpoint on held-out train clips (never the eval split).

  python scripts/eval/fit_blend.py measure --single runs/m1_v2_T/ckpt_best.pt --recurrent runs/m2_v4/ckpt_best.pt \
      --name m1_v2_T+m2_v4
  python scripts/eval/fit_blend.py choose --name m1_v2_T+m2_v4
  python scripts/eval/fit_blend.py write --single ... --recurrent ... --write runs/blend_v1 \
      --w-near 0.8 --w-far 0.2 --x-switch 20 --width 10 --t-single 1.41 --t-recurrent 1.5

measure runs both models at 10 Hz on every held-out clip (the recurrent one with the odometry noise of the core
suite) and scores every 5th frame.  For each weight of the recurrent map it keeps one confusion matrix per clip and
10 m distance bin, so any step-shaped weight profile can be scored afterwards without running the models again.  It
also sums the NLL of both models over a grid of temperatures.  choose ranks the profiles, with a two-fold check:
picked on one half of the clips, scored on the other.  write stores the blend checkpoint.  Results go to
runs/eval/probes/blend_<name>.{npz,json}.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap import paths  # noqa: E402
from tanitmap.data.batch import prepare_eval_rig  # noqa: E402
from tanitmap.data.datasets import FrameDataset, available, pack_args, train_val_split  # noqa: E402
from tanitmap.eval.metrics import upsample_to_fine  # noqa: E402
from tanitmap.eval.runner import EVAL_ROOT, labels02, load_checkpoint, noisy_odometry  # noqa: E402
from tanitmap.geometry.bev import NOT_SEEN, se2_from_se3  # noqa: E402
from tanitmap.models.blend import BlendConfig, same_inputs, save_blend  # noqa: E402
from tanitmap.models.mapper import crop_gt  # noqa: E402

C, BIN_M, N_BINS = 8, 10, 10
WEIGHTS = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0)         # weight of the recurrent map
TEMPS = np.round(np.arange(0.8, 3.01, 0.1), 2)
PROBES = EVAL_ROOT / "probes"


def read(ckpt: str) -> dict:
    return torch.load(paths.ROOT / ckpt, map_location="cpu", weights_only=False)


def temperature_of(sd: dict) -> float:
    return float((sd["cfg"].get("extra") or {}).get("temperature") or 1.0)


def iou_of(cm: np.ndarray) -> np.ndarray:
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    return tp / np.maximum(cm.sum(-1) + cm.sum(-2) - tp, 1)


def miou_of(cm: np.ndarray) -> np.ndarray:
    return iou_of(cm)[..., 1:].mean(-1)


@torch.no_grad()
def measure(a):
    dev = "cuda"
    sd1, sd2 = read(a.single), read(a.recurrent)
    if not same_inputs(sd1["cfg"], sd2["cfg"]):
        raise SystemExit("the two checkpoints differ in architecture or data preparation")
    t1 = temperature_of(sd1)
    del sd1, sd2
    single, k1 = load_checkpoint(str(paths.ROOT / a.single), dev)
    rec, k2 = load_checkpoint(str(paths.ROOT / a.recurrent), dev)
    if (k1, k2) != ("m1", "m2"):
        raise SystemExit("--single needs a Mode-1 and --recurrent a Mode-2 checkpoint")
    single.cfg.extra = {k: v for k, v in single.cfg.extra.items() if k != "temperature"}          # raw logits here
    prep = single.cfg.extra.get("prep")
    source = (prep or {}).get("source", "")
    recs = train_val_split(available("train", source=source))[1]
    recs = recs[: a.max_clips] if a.max_clips else recs
    # t2 = 0 marks the two models alone; space "geo" averages log-probabilities instead of probabilities
    confs = [("prob", 0.0, 0.0), ("prob", 0.0, 1.0)]
    confs += [("prob", t2, w) for t2 in (1.0, 1.4, 1.8) for w in WEIGHTS[1:-1]]
    confs += [("geo", 1.4, w) for w in WEIGHTS[1:-1]]
    cm = np.zeros((len(recs), len(confs), N_BINS, C, C))
    nll = np.zeros((2, len(TEMPS)))
    n_cells, t0 = 0, time.time()
    for ci, r in enumerate(recs):
        ds = FrameDataset("train", recs=[r], random_t=False, frames=list(range(r.T)), **pack_args(prep))
        frames = [t for _, t in ds.items]
        T_true = se2_from_se3(torch.stack([torch.from_numpy(ds.clips[0].pose(t)) for t in frames]).double())
        T_raw = noisy_odometry(T_true, 1.0, int(r.sha12[:6], 16)).to(dev)
        state, t_prev, j, geo = None, 0.0, 0, {}
        conf = torch.zeros(len(confs), N_BINS, C, C, dtype=torch.float64, device=dev)
        for b in DataLoader(ds, batch_size=8, shuffle=False, num_workers=4):
            x = prepare_eval_rig(b, dev, None, prep)
            hw = tuple(x["images"].shape[-2:])
            if not geo:
                with torch.autocast("cuda", dtype=torch.bfloat16):              # the precision of the core suite's Mode 2
                    geo = rec.m1.geometry({k: v[:1] for k, v in x["rig"].items()}, hw)
            for i in range(x["images"].shape[0]):
                im, rig = x["images"][i:i + 1], {k: v[i:i + 1] for k, v in x["rig"].items()}
                pv = x["pix_valid"][i:i + 1] if x["pix_valid"] is not None else None
                t_us = float(b["t_us"][i])
                prior = None if state is None else (torch.linalg.inv(T_raw[j]) @ T_raw[j - 1]).float()[None]
                dt = torch.tensor([0.0 if state is None else (t_us - t_prev) / 1e6], device=dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o2, state = rec.step(im, rig, state, prior, dt, pv, geo=geo, correct=True)
                t_prev, j = t_us, j + 1
                if (j - 1) % a.score_every:
                    continue
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o1 = single(im, rig, pv, geo)
                l1, l2 = crop_gt(o1["logits"]).float(), crop_gt(o2["logits"]).float()
                codes = x["codes"][i:i + 1]
                c = codes.long()
                seen = c != NOT_SEEN
                row = (torch.arange(c.shape[1], device=dev) // (c.shape[1] // N_BINS)).view(1, -1, 1).expand_as(c)
                base = (row * C * C + c * C)[seen]
                p1 = torch.softmax(l1 / t1, 1)
                p2s = {t2: torch.softmax(l2 / (t2 or 1.0), 1) for t2 in (0.0, 1.0, 1.4, 1.8)}
                for k, (space, t2, w) in enumerate(confs):
                    p2 = p2s[t2]
                    p = (w * p2 + (1 - w) * p1 if space == "prob" else
                         torch.softmax(w * p2.clamp_min(1e-8).log() + (1 - w) * p1.clamp_min(1e-8).log(), 1))
                    pred = upsample_to_fine(p).argmax(1)
                    conf[k] += torch.bincount(base + pred[seen], minlength=N_BINS * C * C).view(N_BINS, C, C)
                lab, s02 = labels02(codes)
                lab, s02 = lab[:, ::2, ::2], s02[:, ::2, ::2]
                for mi, lg in enumerate((l1, l2)):
                    v = lg[..., ::2, ::2].permute(0, 2, 3, 1)[s02]
                    for ti, T in enumerate(TEMPS):
                        nll[mi, ti] += float(F.cross_entropy(v / float(T), lab[s02], reduction="sum"))
                n_cells += int(s02.sum())
        cm[ci] = conf.cpu().numpy()
        print(f"{ci + 1}/{len(recs)} {r.sha12} single {miou_of(cm[:ci + 1, 0].sum((0, 1))):.4f} recurrent "
              f"{miou_of(cm[:ci + 1, 1].sum((0, 1))):.4f} {time.time() - t0:.0f} s", flush=True)
    PROBES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PROBES / f"blend_{a.name}.npz", cm=cm, space=[c[0] for c in confs], t2=[c[1] for c in confs],
                        w=[c[2] for c in confs], nll=nll / n_cells, temps=TEMPS, t1=t1, sha12=[r.sha12 for r in recs],
                        single=a.single, recurrent=a.recurrent)


def choose(a):
    z = np.load(PROBES / f"blend_{a.name}.npz")
    cm, space, t2, w = z["cm"], z["space"], z["t2"], z["w"]
    n = len(cm)
    out = {"clips": n, "single": str(z["single"]), "recurrent": str(z["recurrent"]), "t_single_used": float(z["t1"])}
    for i, m in enumerate(("single", "recurrent")):
        out[f"t_{m}_nll"] = float(z["temps"][z["nll"][i].argmin()])
    by_bin = {m: [round(float(v), 4) for v in miou_of(cm[:, i].sum(0))] for i, m in enumerate(("single", "recurrent"))}
    out["by_10m"] = by_bin
    profiles = []                                  # (family, space, t2, near config, far config, switch bin)
    profiles += [("single", "", 0, 0, 0, 0), ("recurrent", "", 0, 1, 1, 0)]
    for sp, tt in sorted({(s, t) for s, t in zip(space, t2) if t > 0}):
        ks = [0, 1] + [k for k in range(len(w)) if space[k] == sp and t2[k] == tt]
        profiles += [("constant", sp, tt, k, k, 0) for k in ks[2:]]
        profiles += [("step", sp, tt, kn, kf, b) for kn in ks for kf in ks if w[kn] > w[kf] for b in range(1, N_BINS)]

    def score(sel):
        S = cm[sel].sum(0)                         # (configs, bins, C, C)
        cum = np.concatenate([np.zeros_like(S[:, :1]), S.cumsum(1)], 1)
        near = np.stack([cum[p[3], p[5]] for p in profiles])
        far = np.stack([cum[p[4], -1] - cum[p[4], p[5]] for p in profiles])
        return miou_of(near + far), iou_of(near + far)

    def describe(k, s):
        f, sp, tt, kn, kf, b = profiles[k]
        return {"family": f, "space": str(sp), "t_recurrent": float(tt), "w_near": float(w[kn]), "w_far": float(w[kf]),
                "x_switch": b * BIN_M, "mIoU": round(float(s[k]), 4)}

    s, iou = score(np.arange(n))
    fam = np.array([p[0] for p in profiles])
    halves = [np.arange(0, n, 2), np.arange(1, n, 2)]
    sh = [score(h)[0] for h in halves]
    out["best"], out["two_fold"] = {}, {}
    for f in ("single", "recurrent", "constant", "step"):
        ks = np.flatnonzero(fam == f)
        k = ks[s[ks].argmax()]
        out["best"][f] = {**describe(k, s), "iou": [round(float(v), 4) for v in iou[k]]}
        out["two_fold"][f] = [round(float(sh[1 - h][ks[sh[h][ks].argmax()]]), 4) for h in (0, 1)]
    out["top_steps"] = [describe(k, s) for k in np.argsort(-np.where(fam == "step", s, -1))[:12]]
    out["constants"] = [describe(k, s) for k in np.flatnonzero(fam == "constant")]
    (PROBES / f"blend_{a.name}.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        if isinstance(v, list):
            print(k, *v, sep="\n  ")
        elif isinstance(v, dict):
            print(k, *(f"{q}: {x}" for q, x in v.items()), sep="\n  ")
        else:
            print(k, v)


def write(a):
    d = paths.ROOT / a.write
    if (d / "ckpt_last.pt").exists():
        raise SystemExit(f"{d} is a training run; choose another directory")
    d.mkdir(parents=True, exist_ok=True)
    cfg = BlendConfig(a.w_near, a.w_far, a.x_switch, a.width, a.t_single, a.t_recurrent)
    save_blend(d / "ckpt_best.pt", read(a.single), read(a.recurrent), cfg,
               {"single": a.single, "recurrent": a.recurrent})
    print(f"wrote {d / 'ckpt_best.pt'}: {cfg}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("measure", "choose", "write"))
    ap.add_argument("--single")
    ap.add_argument("--recurrent")
    ap.add_argument("--name")
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--score-every", type=int, default=5)
    ap.add_argument("--write")
    ap.add_argument("--w-near", type=float, default=1.0)
    ap.add_argument("--w-far", type=float, default=0.0)
    ap.add_argument("--x-switch", type=float, default=20.0)
    ap.add_argument("--width", type=float, default=10.0)
    ap.add_argument("--t-single", type=float, default=1.0)
    ap.add_argument("--t-recurrent", type=float, default=1.0)
    a = ap.parse_args()
    {"measure": measure, "choose": choose, "write": write}[a.cmd](a)


if __name__ == "__main__":
    main()
