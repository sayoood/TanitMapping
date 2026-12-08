#!/usr/bin/env python
"""Road-surface colour targets: one de-occluded world-frame colour mosaic of the paved road per clip.

  python scripts/data/build_colormap.py --sets eval,val,train --limit-train 1500 [--debug] [--out-dir DIR]

Every front-camera frame is projected onto its local ground plane (z = 0 of the rig frame at that time) and
gathered in a world-frame raster at 0.1 m (planar SE(2) poses).  Only cells the frame's map label marks as paved
road surface (tanitmap.geometry.bev.ROAD_SURFACE, dilated by --road-dilate cells) take observations: verges,
vegetation, kerbs and barriers are not flat, so their ground-plane projection is a smear, not a colour (cm2 took
them in, and beside motorways they were most of the mosaic).  The colour of a cell is a robust M-estimate over all
its observations: iteratively re-weighted least squares with a Cauchy kernel on the RGB residual whose scale is
annealed from 4 sigma down to sigma (graduated non-convexity), starting from the weighted mean.  cm2 started from
the nearest view, so a vehicle in that view could lock in.  Each observation is weighted by its squared
ground-footprint density (pixels per cell), so the sharpest views dominate.
That density is capped at its value for ground --cap-m metres straight ahead: nearer views count equally, so the
few views from right in front of the vehicle cannot outweigh the rest. Those views are where the ego shadow and
any ego-body remnant appear. Pixels of the ego body are excluded with the rig ego mask
(tanitmap/data/egomask.py).  The weight also fades to zero over --feather-px pixels towards the image border and
the ego body, so neighbouring frames blend instead of leaving one hard seam (a wedge) per frame.
Before the robust fit, the clip is radiometrically self-calibrated (photometric_align): log colour = log albedo +
G(image position) + E(frame).  G is a smooth illumination field (the headlight pattern at night, vignetting) and
E the exposure.  Without it, every cell takes the brightness of its nearest view, and night mosaics tile into
headlight-lit patches, one per frame.
  * Anything above the road plane (vehicles, people, poles) projects onto different ground cells from different
    viewpoints, so it disagrees with the views that see the road itself and is down-weighted.
  * Moving objects occupy a cell in only a few frames and are rejected the same way.
  * Cells whose observations never agree (e.g. the ground under a parked car that no frame sees) get a low inlier
    share and hence a low confidence; training ignores them.
  * Light sources at night (cm4): tail and brake lights of the vehicles alongside and ahead light the road beside
    them red, and their lens flare reaches down onto the road in the image.  Such a vehicle keeps pace, so its glow
    sits in exactly the near, dense views that dominate the weighted fit, and cm3 baked red and white streaks into
    night targets.  In night frames (median image luminance < --night-lum) pixels that are clipped (max channel >
    --clip-thr) or red light (R > --red-min and R > --red-ratio x G, with a --light-dilate px halo) are not
    observations.  Headlit and sodium-lit asphalt (a much lower red/green ratio) stays; day frames are untouched.
  * Relighting amplifies noise: image regions whose fitted illumination gain is below --min-gain (dark periphery
    at night, where relighting multiplies the pixel several-fold) blew cells out to white in cm3; their
    observations are dropped (cm4).
  * Lights of other vehicles light a new patch of the neighbouring lanes in every frame.  The near (dense) views
    see it lit and outweigh the rest, so the density-weighted inlier share looked consistent and cm3 kept a
    sawtooth comb there.  In night clips (>= half the frames dark) cm4 also counts every view that resolves the
    cell (>= 1 px per cell) once and takes the lower of the two inlier shares (when >= 3 such views exist), except
    on cells the labels mark as paint: retroreflective paint changes brightness with the viewing distance, so its
    honest views disagree too (counting them removed much of the paint target weight in a trial).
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
import zlib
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
from tanitmap.geometry.bev import ROAD_SURFACE, se2_from_se3  # noqa: E402
from tanitmap.geometry.project import project  # noqa: E402
from tanitmap.server.data_api import ego_mask  # noqa: E402

RES = 0.1
X_MAX, Y_HALF = 100.0, 30.0
PAINT = (2, 3, 4)        # lane line, crosswalk, arrow / text
VERSION = "cm4"          # cm2: rig ego masks, density cap; cm3: road surface only, feathered views, annealed IRLS;
                         # cm4: night light-source mask
OUT = COLORMAP           # --out-dir


def smooth01(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0, 1)
    return x * x * (3 - 2 * x)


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


NBU, NBV = 96, 54          # image-space bins (10 px at 960 x 540) of the illumination field
LIGHT = {"night_lum": 0.15, "clip_thr": 0.94, "red_min": 0.12, "red_ratio": 2.5, "dilate": 2}


@torch.no_grad()
def light_mask(img: torch.Tensor, p: dict) -> torch.Tensor | None:
    """img (1, 3, H, W) in [0, 1] -> (1, 1, H, W) float, 1 = light source / glare (night frames only), else None.
    Clipped pixels are dropped as they are (retroreflective paint under the headlights clips too: a halo around
    it would remove the paint).  Red light (R > red_ratio x G; blue is near zero in this camera at night and says
    nothing) is dropped with a halo of `dilate` px, its fading glow."""
    R, Gc, B = img[:, 0:1], img[:, 1:2], img[:, 2:3]
    lum = 0.299 * R + 0.587 * Gc + 0.114 * B
    if float(lum.median()) >= p["night_lum"]:
        return None
    clip = (img.amax(1, keepdim=True) > p["clip_thr"]).float()
    red = ((R > p["red_min"]) & (R > p["red_ratio"] * Gc)).float()
    d = int(p["dilate"])
    if d > 0:
        red = F.max_pool2d(red, 2 * d + 1, 1, d)
    return torch.maximum(clip, red)


@torch.no_grad()
def photometric_align(col, idx, binv, frv, NC: int, NF: int, dev, iters: int = 8, robust_iters: int = 2,
                      sigma: float = 0.3, sub: int = 4) -> dict:
    """Radiometric self-calibration of one clip, applied in place to col (M, 3) uint8.

    log colour = log albedo(cell) + G(image bin) + E(frame) + noise, per RGB channel.
    G is a smooth image-space illumination field: the headlight pattern at night, vignetting.  E is the per-frame
    exposure.  The model is linear, so it is fitted by least squares with block-coordinate descent (albedo, then G
    and E), starting from G = E = 0 and with every observation weighted equally.  Two points matter:
    - Density weights would make each cell's albedo its nearest view, coupling albedo and G and stalling the
      descent.  They belong to the final mosaic, not to the illumination model.
    - A robust kernel from the start would treat the illumination difference between a near and a far view itself
      as an outlier.  So the last robust_iters iterations only are robust (Cauchy on the log-RGB residual).
    G is smoothed by a normalised 3x3 convolution over bins.  G and E are gauged to zero mean over the
    observations, so the mosaic keeps the clip's average brightness.  A clip that stands still sees every cell
    through one image bin only; it is degenerate and stays at G = E = 0.  Estimation uses every sub-th observation
    (thousands per bin remain); the result is applied to all.  Returns summary statistics, with the residual RMS
    per iteration."""
    M = idx.numel()
    CH = 1 << 23
    NB = NBU * NBV
    G = torch.zeros(NB, 3, device=dev)
    E = torch.zeros(NF, 3, device=dev)
    a = torch.zeros(NC, 3, device=dev)
    k = torch.tensor([1.0, 2.0, 1.0], device=dev)
    k = ((k[:, None] * k[None]) / 16).view(1, 1, 3, 3)

    def parts(step=sub):
        for s0 in range(0, M, CH):
            sl = slice(s0, min(M, s0 + CH), step)
            yield sl, idx[sl].long(), binv[sl].long(), frv[sl].long()

    def logc(sl):
        return torch.log((col[sl].float() + 1) / 256)

    def weight(r, robust):
        return 1 / (1 + (r.norm(dim=1) / sigma) ** 2) if robust else torch.ones_like(r[:, 0])

    rms = []
    dg = de = None
    for it in range(iters):
        robust = it >= iters - robust_iters
        na = torch.zeros(NC, 3, device=dev)
        da = torch.zeros(NC, device=dev)
        for sl, ii, bb, ff in parts():
            q = logc(sl) - G[bb] - E[ff]
            w = weight(q - a[ii], robust)
            na.index_add_(0, ii, q * w[:, None])
            da.index_add_(0, ii, w)
        a = na / da.clamp_min(1e-20)[:, None]
        del na, da
        ng = torch.zeros(NB, 3, device=dev)
        dg = torch.zeros(NB, device=dev)
        ne = torch.zeros(NF, 3, device=dev)
        de = torch.zeros(NF, device=dev)
        se = sn = 0.0
        for sl, ii, bb, ff in parts():
            L = logc(sl) - a[ii]
            r = L - G[bb] - E[ff]
            w = weight(r, robust)
            se += float((r.square().sum(1) * w).sum())
            sn += float(w.sum())
            ng.index_add_(0, bb, (L - E[ff]) * w[:, None])
            dg.index_add_(0, bb, w)
            ne.index_add_(0, ff, (L - G[bb]) * w[:, None])
            de.index_add_(0, ff, w)
        rms.append(round((se / max(sn, 1e-9) / 3) ** 0.5, 4))
        lam_g = 1e-3 * float(dg.sum()) / NB
        lam_e = 1e-3 * float(de.sum()) / NF
        num = F.conv2d(F.pad(ng.T.reshape(3, 1, NBV, NBU), (1, 1, 1, 1), mode="replicate"), k)
        den = F.conv2d(F.pad(dg.view(1, 1, NBV, NBU), (1, 1, 1, 1), mode="replicate"), k)
        G = (num / (den + lam_g)).reshape(3, NB).T.contiguous()
        E = ne / (de + lam_e)[:, None]
        G = G - (G * dg[:, None]).sum(0) / dg.sum().clamp_min(1e-20)
        E = E - (E * de[:, None]).sum(0) / de.sum().clamp_min(1e-20)
    for sl, ii, bb, ff in parts(1):
        col[sl] = (torch.exp(logc(sl) - G[bb] - E[ff]) * 256 - 1).clamp(0, 255).round().byte()
    gm, em = G.mean(1), E.mean(1)
    sg, se_ = dg > 0.01 * dg.max(), de > 0.01 * de.max()
    return {"gain_field": [round(float(gm[sg].min().exp()), 3), round(float(gm[sg].max().exp()), 3)],
            "exposure": [round(float(em[se_].min().exp()), 3), round(float(em[se_].max().exp()), 3)],
            "photo_rms": rms, "_G": G}


@torch.no_grad()
def build(rec: corpus.ClipRecord, dev: str, sigma: float, iters: int, debug: bool, pool: ThreadPoolExecutor,
          stride: int = 1, cap_m: float = 6.0, photo: bool = True, road_dilate: int = 3,
          feather_px: float = 24.0, dens_pow: float = 2.0, near_ramp_m: float = 5.0,
          light: dict | None = None, min_gain: float = 0.35, view_agree: bool = True) -> dict:
    tg0 = time.time()
    n_night = 0
    lm_px = lm_tot = 0.0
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
    hood_np = ego_mask(rec.sha12)
    hood = torch.from_numpy(hood_np).to(dev).float()[None, None]
    # distance (px) of every image pixel to the ego body, for the feathered weight
    hdist = cv2.distanceTransform((~hood_np).astype(np.uint8), cv2.DIST_L2, 5) if hood_np.any() else \
        np.full(hood_np.shape, 1e4, np.float32)
    hdist = torch.from_numpy(hdist.astype(np.float32)).to(dev)[None, None]
    gh, gw = G.header["shape"]
    road_lut = torch.zeros(256, dtype=torch.bool, device=dev)
    road_lut[list(ROAD_SURFACE)] = True
    paint_lut = torch.zeros(256, dtype=torch.bool, device=dev)
    paint_lut[list(PAINT)] = True

    def road_cells(t: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(gh, gw) bool: paved road in frame t's label window, dilated by road_dilate cells; (gh, gw) bool: paint."""
        c = torch.from_numpy(np.frombuffer(zlib.decompress(G.raw(t)), np.uint8).reshape(gh, gw).copy()).to(dev).long()
        m = road_lut[c].float()[None, None]
        if road_dilate > 0:
            m = F.max_pool2d(m, 2 * road_dilate + 1, 1, road_dilate)
        return m[0, 0] > 0, paint_lut[c]

    # near ramp: a view's weight rises over near_ramp_m metres of ground from the blind zone in front of the car
    # (bonnet, image bottom).  Without it a cell switches abruptly from one frame's nearest view to the next frame's,
    # and the mosaic tiles into one band per frame wherever the illumination differs between frames.
    XX, YY = torch.meshgrid((torch.arange(gh, device=dev) + 0.5) * RES,
                            -Y_HALF + (torch.arange(gw, device=dev) + 0.5) * RES, indexing="ij")
    uvg, vg, _, _ = project(rig, torch.stack([XX, YY, torch.zeros_like(XX)], -1).view(1, -1, 3))
    Hi0, Wi0 = hood_np.shape
    grg = torch.stack([(uvg[..., 0] + 0.5) / Wi0 * 2 - 1, (uvg[..., 1] + 0.5) / Hi0 * 2 - 1], -1).view(1, 1, -1, 2)
    hg = F.grid_sample(hood, grg.float(), align_corners=False).view(gh, gw)
    blind = (~(vg.view(gh, gw) & (hg < 0.5)) & (XX < 20.0)).cpu().numpy()
    if near_ramp_m > 0 and blind.any():
        near = cv2.distanceTransform((~blind).astype(np.uint8), cv2.DIST_L2, 5) * RES
        ramp = smooth01(torch.from_numpy(near.astype(np.float32)).to(dev) / near_ramp_m)
    else:
        ramp = torch.ones(gh, gw, device=dev)
    del XX, YY, uvg, vg, grg, hg
    pc = torch.tensor([[[cap_m, 0.0, 0.0]]], device=dev)
    u0c, _, _, _ = project(rig, pc)
    uxc, _, _, _ = project(rig, pc + pc.new_tensor([RES, 0, 0]))
    uyc, _, _, _ = project(rig, pc + pc.new_tensor([0, RES, 0]))
    ld_cap = float(torch.log2((uxc - u0c).norm(dim=-1) * (uyc - u0c).norm(dim=-1)).view(-1)[0])
    ct, st = math.cos(g["theta"]), math.sin(g["theta"])
    corners = np.array([[0, -Y_HALF, 1], [0, Y_HALF, 1], [X_MAX, -Y_HALF, 1], [X_MAX, Y_HALF, 1]], np.float64)

    NC = Hm * Wm
    nobs = torch.zeros(NC, device=dev)
    dmax = torch.zeros(NC, device=dev)
    idx_l, col_l, ld_l = [], [], []            # per observation: cell (int32), colour (uint8), log2 density (fp16)
    fe_l = []                                  # feather weight (fp16)
    pt_l = []                                  # the frame's label says paint at the cell (bool)
    bin_l, fr_l = [], []                       # image bin and frame (int16) for the radiometric calibration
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
        gi, gj = (x / RES).long().clamp(0, gh - 1), ((y + Y_HALF) / RES).long().clamp(0, gw - 1)
        rm, pm = road_cells(t)
        on = rm[gi, gj]
        rr, cc, x, y, gi, gj = rr[on], cc[on], x[on], y[on], gi[on], gj[on]
        pnt = pm[gi, gj]
        del rm, pm
        del X, Y, mu, mv, keep, on
        if x.numel() == 0:
            continue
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
        hd = F.grid_sample(hdist, gr, align_corners=False).view(-1)
        ok = valid.view(-1) & (hm < 0.5) & (dens > 1e-4)
        lm = light_mask(img, light) if light is not None else None
        if lm is not None:                                  # night: drop light sources and their glare
            n_night += 1
            lmv = F.grid_sample(lm, gr, align_corners=False).view(-1) >= 0.5
            lm_px += float((ok & lmv).sum())
            lm_tot += float(ok.sum())
            ok = ok & ~lmv
        i_f = rr[ok] * Wm + cc[ok]
        d_f = dens[ok]
        uvf = uv.reshape(-1, 2)[ok]
        bd = torch.minimum(torch.minimum(uvf[:, 0], Wi - 1 - uvf[:, 0]), torch.minimum(uvf[:, 1], Hi - 1 - uvf[:, 1]))
        fe = smooth01(bd / feather_px) * smooth01(hd[ok] / (feather_px / 2)) * ramp[gi[ok], gj[ok]]
        nobs.index_add_(0, i_f, torch.ones_like(d_f))
        dmax.scatter_reduce_(0, i_f, d_f, "amax", include_self=True)
        idx_l.append(i_f.int())
        col_l.append((col[:, ok].T * 255).round().byte())
        ld_l.append(torch.log2(d_f).half())
        fe_l.append(fe.clamp_min(1e-3).half())
        pt_l.append(pnt[ok])
        bu = (uvf[:, 0] / Wi * NBU).long().clamp(0, NBU - 1)
        bv = (uvf[:, 1] / Hi * NBV).long().clamp(0, NBV - 1)
        bin_l.append((bv * NBU + bu).short())
        fr_l.append(torch.full_like(bu, t // stride).short())
    torch.cuda.synchronize()
    t_gather = time.time() - tg0
    if not idx_l:
        return {"skipped": "no road surface in view"}
    idx = torch.cat(idx_l)
    col = torch.cat(col_l)
    ld = torch.cat(ld_l)
    fe = torch.cat(fe_l)
    pt = torch.cat(pt_l)
    del pt_l
    binv, frv = torch.cat(bin_l), torch.cat(fr_l)
    del idx_l, col_l, ld_l, fe_l, bin_l, fr_l
    M = idx.numel()
    naive_raw = None
    photo_stats = {}
    n_dark = 0
    if photo:
        if debug:
            naive_raw = col.clone()
        photo_stats = photometric_align(col, idx, binv, frv, NC, (n + stride - 1) // stride, dev)
        if min_gain > 0:                    # image regions this dark are noise once relit (cm4)
            keep = photo_stats["_G"].mean(1)[binv.long()] >= math.log(min_gain)
            n_dark = int((~keep).sum())
            if n_dark:
                idx, col, ld, fe, pt = idx[keep], col[keep], ld[keep], fe[keep], pt[keep]
                if naive_raw is not None:
                    naive_raw = naive_raw[keep]
                nobs = torch.zeros(NC, device=dev).index_add_(0, idx.long(), torch.ones_like(idx, dtype=torch.float32))
                dmax = torch.zeros(NC, device=dev).scatter_reduce_(0, idx.long(), torch.exp2(ld.float()), "amax",
                                                                  include_self=True)
            del keep
    del binv, frv
    M = idx.numel()
    t_photo = time.time() - tg0 - t_gather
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

    def b(sl):                                                # min(density, density at cap_m)^dens_pow x feather
        return torch.exp2(dens_pow * ld[sl].float().clamp(max=ld_cap)) * fe[sl].float()

    def resid(sl, ii, est):
        return (col[sl].float() / 255 - est[ii]).norm(dim=1)

    naive = None
    if debug:                                                 # classic orthomosaic of the uncorrected colours
        col_c = col
        if naive_raw is not None:
            col = naive_raw
        naive = wmean(lambda sl, ii: b(sl))
        col = col_c
        del naive_raw, col_c
        if "_G" in photo_stats:
            gimg = (torch.exp(photo_stats["_G"]).view(NBV, NBU, 3) * 128).clamp(0, 255).byte().cpu().numpy()
            cv2.imwrite(str(OUT / f"{rec.sha12}.gain.png"),
                        cv2.resize(gimg[:, :, ::-1], (NBU * 10, NBV * 10), interpolation=cv2.INTER_NEAREST))
    est = wmean(lambda sl, ii: b(sl))                         # weighted mean, then a shrinking robust kernel
    for s in [4 * sigma, 2 * sigma] + [sigma] * iters:
        prev = est
        est = wmean(lambda sl, ii: b(sl) / (1 + (resid(sl, ii, prev) / s) ** 2))
    # view agreement (cm4): night clips only, not on paint (retroreflective paint changes brightness with the
    # viewing distance, so honest views of it disagree; tested: counting it removed much of the paint target weight)
    night_clip = n_night >= 0.5 * ((n + stride - 1) // stride)
    va = view_agree and night_clip
    num = torch.zeros(NC, device=dev)
    den = torch.zeros(NC, device=dev)
    num_r = torch.zeros(NC, device=dev)
    den_r = torch.zeros(NC, device=dev)
    pcnt = torch.zeros(NC, device=dev)
    for sl, ii in chunks():
        bb = b(sl)
        k = 1 / (1 + (resid(sl, ii, est) / sigma) ** 2)
        num.index_add_(0, ii, bb * k)
        den.index_add_(0, ii, bb)
        if va:                              # every view that resolves the cell (>= 1 px per cell) counts once
            rv = (ld[sl].float() >= 0).float()
            num_r.index_add_(0, ii, rv * k)
            den_r.index_add_(0, ii, rv)
            pcnt.index_add_(0, ii, pt[sl].float())
    inl = num / den.clamp_min(1e-20)
    va_cells = 0
    if va:
        inl_r = num_r / den_r.clamp_min(1e-20)
        use = (den_r >= 3) & (pcnt < 0.3 * nobs) & (inl_r < inl)
        va_cells = int(use.sum())
        inl = torch.where(use, inl_r, inl)
        del inl_r, use
    del num, den, num_r, den_r, pcnt, pt
    conf = ((inl - 0.35) / 0.45).clamp(0, 1) * (nobs / 4).clamp(max=1)

    torch.cuda.synchronize()
    t_irls = time.time() - tg0 - t_gather - t_photo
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
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / f"{rec.sha12}.jpg"), rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(OUT / f"{rec.sha12}.aux.png"), aux)
    if debug:
        nv = (crop(naive).clamp(0, 1) * 255).round().byte().cpu().numpy()
        cv2.imwrite(str(OUT / f"{rec.sha12}.naive.jpg"), nv[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    geo = {"theta": g["theta"], "u0": g["u0"] + ca * RES, "v0": g["v0"] + ra * RES, "res": RES,
           "H": rb - ra, "W": cb - ca, "version": VERSION, "sigma": sigma, "iters": iters, "frames": n, "cap_m": cap_m,
           "road_dilate": road_dilate, "feather_px": feather_px, "dens_pow": dens_pow, "near_ramp_m": near_ramp_m,
           "observations": int(idx.numel()), "seen_cells": int(occ.sum()),
           "conf_mean_seen": float(conf.view(Hm, Wm)[occ].mean()),
           "t_gather_s": round(t_gather, 1), "t_photo_s": round(t_photo, 1), "t_irls_s": round(t_irls, 1),
           "light": light, "night_frames": n_night, "light_masked": round(lm_px / max(lm_tot, 1.0), 4),
           "min_gain": min_gain, "dark_dropped": n_dark, "view_agree": va, "view_agree_cells": va_cells,
           "photo": photo, **{k: v for k, v in photo_stats.items() if not k.startswith("_")}}
    (OUT / f"{rec.sha12}.json").write_text(json.dumps(geo))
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
    ap.add_argument("--cap-m", type=float, default=6.0, help="density cap: ground this far straight ahead")
    ap.add_argument("--no-photo", action="store_true", help="skip the radiometric self-calibration")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--shard", default="0/1", help="i/n: build every n-th clip from the i-th (parallel builders)")
    ap.add_argument("--frame-stride", type=int, default=1,
                    help="observation frames on the 10 Hz grid (cm3: 1; cm2 used 2 = 5 Hz, too few views to blend)")
    ap.add_argument("--road-dilate", type=int, default=3, help="road label dilation (cells of 0.1 m)")
    ap.add_argument("--feather-px", type=float, default=24.0,
                    help="weight ramp towards the image border (ego body: half of it), pixels at 960 x 540")
    ap.add_argument("--dens-pow", type=float, default=2.0,
                    help="observation weight = min(density, density at --cap-m) ^ dens_pow (cm2: 2)")
    ap.add_argument("--near-ramp-m", type=float, default=5.0,
                    help="view weight ramp (m of ground) from the blind zone in front of the car")
    ap.add_argument("--out-dir", default="", help="write here instead of data/colormap (trials)")
    ap.add_argument("--no-light-mask", action="store_true", help="keep night light sources (cm3 behaviour)")
    ap.add_argument("--night-lum", type=float, default=LIGHT["night_lum"], help="night frame: median luminance below")
    ap.add_argument("--clip-thr", type=float, default=LIGHT["clip_thr"], help="night: clipped pixel, max channel above")
    ap.add_argument("--red-min", type=float, default=LIGHT["red_min"])
    ap.add_argument("--red-ratio", type=float, default=LIGHT["red_ratio"], help="night: red light, R > ratio x G, B")
    ap.add_argument("--light-dilate", type=int, default=LIGHT["dilate"], help="px at 960 x 540")
    ap.add_argument("--min-gain", type=float, default=0.35,
                    help="drop observations from image regions whose fitted illumination gain is below (0: keep)")
    ap.add_argument("--no-view-agree", action="store_true",
                    help="confidence from the density-weighted inlier share only (cm3)")
    ap.add_argument("--min-avail-gb", type=float, default=10.0,
                    help="wait while the host has less available memory (shared machine)")
    a = ap.parse_args()
    global OUT
    if a.out_dir:
        OUT = Path(a.out_dir).resolve()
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
    si, sn = (int(v) for v in a.shard.split("/"))
    recs = recs[si::sn]
    light = None if a.no_light_mask else {"night_lum": a.night_lum, "clip_thr": a.clip_thr, "red_min": a.red_min,
                                          "red_ratio": a.red_ratio, "dilate": a.light_dilate}
    pool = ThreadPoolExecutor(6)
    t0 = time.time()
    done = 0
    for i, r in enumerate(recs):
        jp = OUT / f"{r.sha12}.json"
        if not a.force and jp.exists() and json.loads(jp.read_text()).get("version") == VERSION:
            continue
        waited = 0
        while mem_available_gb() < a.min_avail_gb:
            if waited == 0:
                print(json.dumps({"waiting_for_memory_gb": round(mem_available_gb(), 1)}), flush=True)
            time.sleep(60)
            waited += 1
        t1 = time.time()
        try:
            geo = build(r, "cuda", a.sigma, a.iters, a.debug, pool, a.frame_stride, a.cap_m, not a.no_photo,
                        a.road_dilate, a.feather_px, a.dens_pow, a.near_ramp_m, light, a.min_gain,
                        not a.no_view_agree)
            msg = {"i": i, "n": len(recs), "sha12": r.sha12, "s": round(time.time() - t1, 1),
                   **{k: geo.get(k) for k in ("H", "W", "observations", "conf_mean_seen", "t_gather_s", "t_photo_s", "t_irls_s", "gain_field", "exposure", "photo_rms", "night_frames", "light_masked", "dark_dropped", "view_agree_cells", "skipped") if k in geo}}
        except Exception as e:  # keep going; the clip is retried on the next run
            msg = {"i": i, "sha12": r.sha12, "error": repr(e)[:300]}
        done += 1
        print(json.dumps(msg), flush=True)
        torch.cuda.empty_cache()
    print(json.dumps({"done": done, "total_s": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
