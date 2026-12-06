#!/usr/bin/env python
"""Road-surface colour targets: one de-occluded world-frame colour mosaic per clip, built without labels.

  python scripts/data/build_colormap.py --sets eval,val,train --limit-train 1500 [--debug]

Every front-camera frame is projected onto its local ground plane (z = 0 of the rig frame at that time) and
gathered in a world-frame raster at 0.1 m (planar SE(2) poses).  The colour of a cell is a robust M-estimate over
all its observations: iteratively re-weighted least squares with a Cauchy kernel on the RGB residual. Each
observation is weighted by its squared ground-footprint density (pixels per cell), so the sharpest views dominate,
and pixels of the ego body are excluded.
  * Anything above the road plane (vehicles, people, poles) projects onto different ground cells from different
    viewpoints, so it disagrees with the views that see the road itself and is down-weighted.
  * Moving objects occupy a cell in only a few frames and are rejected the same way.
  * Cells whose observations never agree (e.g. the ground under a parked car that no frame sees) get a low inlier
    share and hence a low confidence; training ignores them.
confidence = clip((inlier share - 0.35) / 0.45, 0, 1) * min(1, observations / 4).

Output: data/colormap/<sha12>.{jpg,aux.png,json} (see tanitmap/data/colormap.py).  --debug also writes the
non-robust density-weighted mean (the classic orthomosaic) as <sha12>.naive.jpg for comparison.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap import paths  # noqa: E402
from tanitmap.data import calib, corpus  # noqa: E402
from tanitmap.data.colormap import COLORMAP  # noqa: E402
from tanitmap.data.datasets import GTPACK, available, train_val_split  # noqa: E402
from tanitmap.data.jpk import JpkReader  # noqa: E402
from tanitmap.geometry.bev import se2_from_se3  # noqa: E402
from tanitmap.geometry.project import project  # noqa: E402
from tanitmap.server.data_api import ego_mask  # noqa: E402

RES = 0.1
X_MAX, Y_HALF = 100.0, 30.0
VERSION = "cm1"


def georef(T2: np.ndarray) -> dict:
    """Mosaic frame aligned with the principal direction of the trajectory, covering every frame's window."""
    xy = T2[:, :2, 2]
    d = xy - xy.mean(0)
    if np.linalg.norm(d, axis=1).max() < 1.0:
        theta = math.atan2(T2[0, 1, 0], T2[0, 0, 0])
    else:
        _, _, vt = np.linalg.svd(d, full_matrices=False)
        theta = math.atan2(vt[0, 1], vt[0, 0])
    corners = np.array([[0, -Y_HALF, 1], [0, Y_HALF, 1], [X_MAX, -Y_HALF, 1], [X_MAX, Y_HALF, 1]], np.float64)
    W = np.einsum("tij,cj->tci", T2, corners)[..., :2].reshape(-1, 2)
    ct, st = math.cos(theta), math.sin(theta)
    u, v = ct * W[:, 0] + st * W[:, 1], -st * W[:, 0] + ct * W[:, 1]
    u0, v0 = u.min() - 1.0, v.min() - 1.0
    return {"theta": theta, "u0": float(u0), "v0": float(v0), "res": RES,
            "W": int(math.ceil((u.max() + 1.0 - u0) / RES)), "H": int(math.ceil((v.max() + 1.0 - v0) / RES))}


@torch.no_grad()
def build(rec: corpus.ClipRecord, dev: str, sigma: float, iters: int, debug: bool, pool: ThreadPoolExecutor,
          stride: int = 1) -> dict:
    tg0 = time.time()
    J = JpkReader(rec.frames_path())
    G = JpkReader(GTPACK / f"{rec.sha12}.gtk")
    Tw = torch.tensor(np.asarray(G.header["T_world_rig"], np.float64))
    T2 = se2_from_se3(Tw).numpy()
    n = min(len(J), len(T2))
    g = georef(T2[:n])
    Hm, Wm = g["H"], g["W"]
    if Hm * Wm > 120e6:
        return {"skipped": f"mosaic too large ({Hm}x{Wm})"}
    cam = calib.cam_arrays(rec.clip_id, corpus.FRONT, J.header["scale"])
    rig = {k: (torch.as_tensor(v).to(dev).long()[None, None] if k == "kind" else
               torch.as_tensor(v, dtype=torch.float32).to(dev)[None, None]) for k, v in cam.items()}
    hood = torch.from_numpy(ego_mask(rec.sha12)).to(dev).float()[None, None]
    ct, st = math.cos(g["theta"]), math.sin(g["theta"])
    corners = np.array([[0, -Y_HALF, 1], [0, Y_HALF, 1], [X_MAX, -Y_HALF, 1], [X_MAX, Y_HALF, 1]], np.float64)

    NC = Hm * Wm
    nobs = torch.zeros(NC, device=dev)
    dmax = torch.zeros(NC, device=dev)
    idx_l, col_l, ld_l = [], [], []            # per observation: cell (int32), colour (uint8), log2 density (fp16)
    futs = {t: pool.submit(J.decode, t) for t in range(0, min(n, 8 * stride), stride)}
    for t in range(0, n, stride):
        img_np = futs.pop(t).result()
        if t + 8 * stride < n:
            futs[t + 8 * stride] = pool.submit(J.decode, t + 8 * stride)
        # window footprint of frame t in mosaic pixels
        Wc = corners @ T2[t].T
        uc, vc = ct * Wc[:, 0] + st * Wc[:, 1], -st * Wc[:, 0] + ct * Wc[:, 1]
        c0 = max(0, int((uc.min() - g["u0"]) / RES) - 1)
        c1 = min(Wm, int((uc.max() - g["u0"]) / RES) + 2)
        r0 = max(0, int((vc.min() - g["v0"]) / RES) - 1)
        r1 = min(Hm, int((vc.max() - g["v0"]) / RES) + 2)
        rr, cc = torch.meshgrid(torch.arange(r0, r1, device=dev), torch.arange(c0, c1, device=dev), indexing="ij")
        rr, cc = rr.reshape(-1), cc.reshape(-1)
        mu = g["u0"] + (cc.double() + 0.5) * RES
        mv = g["v0"] + (rr.double() + 0.5) * RES
        X, Y = ct * mu - st * mv, st * mu + ct * mv
        Ti = torch.as_tensor(np.linalg.inv(T2[t]), device=dev)
        x = Ti[0, 0] * X + Ti[0, 1] * Y + Ti[0, 2]
        y = Ti[1, 0] * X + Ti[1, 1] * Y + Ti[1, 2]
        keep = (x >= 0) & (x < X_MAX) & (y.abs() < Y_HALF)
        rr, cc, x, y = rr[keep], cc[keep], x[keep].float(), y[keep].float()
        del X, Y, mu, mv, keep
        p = torch.stack([x, y, torch.zeros_like(x)], -1)[None]
        uv, valid, _, _ = project(rig, p)
        ux, _, _, _ = project(rig, p + p.new_tensor([RES, 0, 0]))
        uy, _, _, _ = project(rig, p + p.new_tensor([0, RES, 0]))
        dens = ((ux - uv).norm(dim=-1) * (uy - uv).norm(dim=-1)).view(-1)        # px^2 per 0.1 m cell
        img = torch.from_numpy(img_np).to(dev).permute(2, 0, 1)[None].float() / 255
        Hi, Wi = img.shape[-2:]
        gr = torch.stack([(uv[..., 0] + 0.5) / Wi * 2 - 1, (uv[..., 1] + 0.5) / Hi * 2 - 1], -1).view(1, 1, -1, 2)
        col = F.grid_sample(img, gr, align_corners=False)[0, :, 0]                  # (3, P)
        hm = F.grid_sample(hood, gr, align_corners=False).view(-1)
        ok = valid.view(-1) & (hm < 0.5) & (dens > 1e-4)
        i_f = rr[ok] * Wm + cc[ok]
        d_f = dens[ok]
        nobs.index_add_(0, i_f, torch.ones_like(d_f))
        dmax.scatter_reduce_(0, i_f, d_f, "amax", include_self=True)
        idx_l.append(i_f.int())
        col_l.append((col[:, ok].T * 255).round().byte())
        ld_l.append(torch.log2(d_f).half())
    torch.cuda.synchronize()
    t_gather = time.time() - tg0
    idx = torch.cat(idx_l)
    col = torch.cat(col_l)
    ld = torch.cat(ld_l)
    del idx_l, col_l, ld_l
    M = idx.numel()
    CH = 1 << 23

    def chunks():
        for s in range(0, M, CH):
            yield slice(s, min(M, s + CH)), idx[s:s + CH].long()

    def wmean(weight):
        """weight(sl, ii) -> (m,) float32; returns the weighted mean colour per cell (NC, 3) in [0, 1]."""
        acc = torch.zeros(NC, 3, device=dev)
        ws = torch.zeros(NC, device=dev)
        for sl, ii in chunks():
            w = weight(sl, ii)
            acc.index_add_(0, ii, col[sl].float() * (w / 255)[:, None])
            ws.index_add_(0, ii, w)
        return acc / ws.clamp_min(1e-20)[:, None]

    def b(sl, p=1.0):                                         # density^(2p)
        return torch.exp2(2 * p * ld[sl].float())

    def resid(sl, ii, est):
        return (col[sl].float() / 255 - est[ii]).norm(dim=1)

    naive = wmean(lambda sl, ii: b(sl)) if debug else None
    est = wmean(lambda sl, ii: b(sl, 2.0))                    # start from (nearly) the sharpest view of each cell
    for _ in range(iters):
        prev = est
        est = wmean(lambda sl, ii: b(sl) / (1 + (resid(sl, ii, prev) / sigma) ** 2))
    num = torch.zeros(NC, device=dev)
    den = torch.zeros(NC, device=dev)
    for sl, ii in chunks():
        bb = b(sl)
        num.index_add_(0, ii, bb / (1 + (resid(sl, ii, est) / sigma) ** 2))
        den.index_add_(0, ii, bb)
    inl = num / den.clamp_min(1e-20)
    del num, den
    conf = ((inl - 0.35) / 0.45).clamp(0, 1) * (nobs / 4).clamp(max=1)

    torch.cuda.synchronize()
    t_irls = time.time() - tg0 - t_gather
    # crop to the observed cells and write
    occ = (nobs > 0).view(Hm, Wm)
    rows, cols = occ.any(1).nonzero().view(-1), occ.any(0).nonzero().view(-1)
    ra, rb, ca, cb = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    crop = lambda a: a.view(Hm, Wm, -1)[ra:rb, ca:cb]
    rgb = (crop(est).clamp(0, 1) * 255).round().byte().cpu().numpy()
    aux = torch.stack([(conf * 255).round(),
                       ((torch.log2(dmax.clamp_min(1e-6)) + 4) * 16).clamp(0, 255).round(),
                       nobs.clamp(max=255)], -1)
    aux = crop(aux).byte().cpu().numpy()
    COLORMAP.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(COLORMAP / f"{rec.sha12}.jpg"), rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(COLORMAP / f"{rec.sha12}.aux.png"), aux)
    if debug:
        nv = (crop(naive).clamp(0, 1) * 255).round().byte().cpu().numpy()
        cv2.imwrite(str(COLORMAP / f"{rec.sha12}.naive.jpg"), nv[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    geo = {"theta": g["theta"], "u0": g["u0"] + ca * RES, "v0": g["v0"] + ra * RES, "res": RES,
           "H": rb - ra, "W": cb - ca, "version": VERSION, "sigma": sigma, "iters": iters, "frames": n,
           "observations": int(idx.numel()), "seen_cells": int(occ.sum()),
           "conf_mean_seen": float(conf.view(Hm, Wm)[occ].mean()),
           "t_gather_s": round(t_gather, 1), "t_irls_s": round(t_irls, 1)}
    (COLORMAP / f"{rec.sha12}.json").write_text(json.dumps(geo))
    return geo


def mem_available_gb() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1e6
    return 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="eval,val,train", help="eval = eval split, val = train hold-out, train = rest")
    ap.add_argument("--limit-train", type=int, default=1500)
    ap.add_argument("--clips", default="", help="comma-separated sha12 list (overrides --sets)")
    ap.add_argument("--sigma", type=float, default=0.08)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--frame-stride", type=int, default=2, help="observation frames (10 Hz grid): 2 = 5 Hz")
    ap.add_argument("--min-avail-gb", type=float, default=10.0,
                    help="wait while the host has less available memory (shared machine)")
    a = ap.parse_args()
    if a.clips:
        recs = [corpus.get(s) for s in a.clips.split(",")]
    else:
        recs = []
        tr, va = train_val_split(available("train"))
        for s in a.sets.split(","):
            if s == "eval":
                recs += available("eval")
            elif s == "val":
                recs += va
            elif s == "train":
                recs += sorted(tr, key=lambda r: r.sha12)[:a.limit_train]
    pool = ThreadPoolExecutor(6)
    t0 = time.time()
    done = 0
    for i, r in enumerate(recs):
        if not a.force and (COLORMAP / f"{r.sha12}.json").exists():
            continue
        waited = 0
        while mem_available_gb() < a.min_avail_gb:
            if waited == 0:
                print(json.dumps({"waiting_for_memory_gb": round(mem_available_gb(), 1)}), flush=True)
            time.sleep(60)
            waited += 1
        t1 = time.time()
        try:
            geo = build(r, "cuda", a.sigma, a.iters, a.debug, pool, a.frame_stride)
            msg = {"i": i, "n": len(recs), "sha12": r.sha12, "s": round(time.time() - t1, 1),
                   **{k: geo.get(k) for k in ("H", "W", "observations", "conf_mean_seen", "t_gather_s", "t_irls_s", "skipped") if k in geo}}
        except Exception as e:  # keep going; the clip is retried on the next run
            msg = {"i": i, "sha12": r.sha12, "error": repr(e)[:300]}
        done += 1
        print(json.dumps(msg), flush=True)
        torch.cuda.empty_cache()
    print(json.dumps({"done": done, "total_s": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
