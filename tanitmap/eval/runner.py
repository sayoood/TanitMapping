"""Reusable evaluation runner: (suite x solution x checkpoint) -> metrics JSON + registry entry.

Solutions
  m1:<ckpt>   per-frame mapper
  m2:<ckpt>   temporal mapper (recurrent memory, learned ego-motion correction)
  m3:<ckpt>   Mode-1 checkpoint + algorithmic world aggregation (registration + log-linear pooling)
  A blend checkpoint (tanitmap/models/blend.py: Mode 1 far ahead, Mode 2 near the car) is run and reported as m2.
A run evaluates every mode the suite lists that the checkpoint supports (an m1 checkpoint yields m1 and m3).

Metric families
  quality      mIoU (7 map classes), per-class IoU / precision / recall / F1, by range band, at 0.1 m
  calibration  ECE, NLL, Brier, reliability diagram
  consistency  temporal consistency TC (agreement of consecutive maps after ego-motion warping with the true
               relative pose) and TC-mIoU, also computed for the GT itself as a ceiling
  ego-motion   for noisy odometry: translation / rotation error of raw vs corrected motion (RPE) and ATE (m3)
  imagination  mIoU on GT cells that no camera can see in the current frame (filled from context / memory)
  compute      wall time per frame for each mode on this run (latency suites measure deploy latency)
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .. import paths
from ..data import corpus
from ..data.batch import prepare_eval_rig
from ..data.datasets import (FrameDataset, MultiCamFrameDataset, available, available_multicam, pack_args,
                             train_val_split)
from ..geometry.bev import N_CLASSES, NOT_SEEN, se2_from_se3, warp_bev, BevGrid
from ..mapping.aggregator import AggConfig, WorldAggregator
from ..models.blend import BlendConfig, BlendMapper
from ..models.mapper import GT_COLS02, GT_ROWS02, Mapper, MapperConfig, crop_gt
from ..models.temporal import TemporalMapper, se2
from .behind import BEHIND, BehindScorer, behind_codes, load_worldmap
from .metrics import MAP_CLASSES, SegAccumulator, ThinF1Accumulator, upsample_to_fine
from .suites import SUITES

WIN02 = BevGrid(0.2, 0.0, 100.0, 30.0)
EVAL_ROOT = paths.RUNS / "eval"


def file_sha(p: Path, n: int = 12) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def load_checkpoint(path: str, dev="cuda"):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    cfg = MapperConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in sd["cfg"].items()})
    cfg.pretrained = False
    if "blend" in sd:
        single, recurrent = Mapper(cfg), TemporalMapper(Mapper(cfg))
        single.load_state_dict(sd["far_ema"])
        recurrent.load_state_dict(sd["near_ema"])
        return BlendMapper(single, recurrent, BlendConfig(**sd["blend"])).to(dev).eval(), "m2"
    m1 = Mapper(cfg)
    w = sd.get("ema", sd.get("model"))
    is_m2 = any(k.startswith("m1.") for k in w)
    if is_m2:
        model = TemporalMapper(m1)
        model.load_state_dict(w)
    else:
        m1.load_state_dict(w)
        model = m1
    return model.to(dev).eval(), ("m2" if is_m2 else "m1")


class TCAccumulator:
    """Temporal consistency of consecutive label maps after warping with the true relative pose."""

    def __init__(self):
        self.agree = 0.0
        self.total = 0.0
        self.conf = torch.zeros(N_CLASSES, N_CLASSES, dtype=torch.float64)

    @torch.no_grad()
    def add(self, prev: torch.Tensor, cur: torch.Tensor, T_cur_prev: torch.Tensor, mask: torch.Tensor):
        """prev, cur (H, W) long labels at 0.2 m on the GT window; T (3, 3) SE(2) prev-rig -> cur-rig; mask (H, W)."""
        oh = F.one_hot(prev, N_CLASSES).permute(2, 0, 1)[None].float()
        ins = torch.ones_like(oh[:, :1])
        w = warp_bev(torch.cat([oh, ins], 1), T_cur_prev[None].float(), WIN02, mode="nearest")[0]
        valid = (w[-1] > 0.5) & mask
        pw = w[:-1].argmax(0)
        a = (pw[valid] == cur[valid])
        self.agree += float(a.sum())
        self.total += float(valid.sum())
        idx = pw[valid] * N_CLASSES + cur[valid]
        self.conf += torch.bincount(idx, minlength=N_CLASSES ** 2).view(N_CLASSES, N_CLASSES).double().cpu()

    def summary(self) -> dict:
        cm = self.conf
        tp = cm.diag()
        iou = tp / (cm.sum(0) + cm.sum(1) - tp).clamp_min(1)
        pres = (cm.sum(0) + cm.sum(1)) > 0
        mi = iou[MAP_CLASSES][pres[MAP_CLASSES]].mean() if pres[MAP_CLASSES].any() else torch.tensor(float("nan"))
        return {"TC": self.agree / max(1.0, self.total), "TC_mIoU": float(mi), "cells": self.total}


class PoseAccumulator:
    def __init__(self):
        self.d = {"raw_t": [], "raw_r": [], "cor_t": [], "cor_r": [], "ate_raw": [], "ate_cor": []}

    def add_step(self, T_true, T_raw, T_cor):
        for name, T in (("raw", T_raw), ("cor", T_cor)):
            E = torch.linalg.inv(T_true.double()) @ T.double()
            self.d[f"{name}_t"].append(float(E[:2, 2].norm()))
            self.d[f"{name}_r"].append(abs(math.degrees(math.atan2(float(E[1, 0]), float(E[0, 0])))))

    def add_ate(self, raw: float, cor: float):
        self.d["ate_raw"].append(raw)
        self.d["ate_cor"].append(cor)

    def summary(self) -> dict:
        out = {}
        for k, v in self.d.items():
            if v:
                out[k + "_mean"] = float(np.mean(v))
                out[k + "_p95"] = float(np.percentile(v, 95))
        return out


def labels02(codes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """codes (B, 1000, 600) -> majority label at 0.2 m and seen mask (B, 500, 300)."""
    c = codes.long()
    seen = c != NOT_SEEN
    oh = F.one_hot(torch.where(seen, c, torch.zeros_like(c)), N_CLASSES).permute(0, 3, 1, 2).float() * seen[:, None]
    oh = F.avg_pool2d(oh, 2)
    s = F.avg_pool2d(seen[:, None].float(), 2)[:, 0]
    return oh.argmax(1), s > 0.5


def noisy_odometry(T_world: torch.Tensor, level: float, seed: int) -> torch.Tensor:
    """Integrate noisy relative motions (same model as training) -> drifting SE(2) world poses (T, 3, 3)."""
    g = torch.Generator().manual_seed(seed)
    out = [T_world[0].clone()]
    for t in range(1, T_world.shape[0]):
        rel = torch.linalg.inv(T_world[t - 1]) @ T_world[t]                       # motion in rig(t-1)
        step = float(rel[:2, 2].norm())
        st = (0.02 + 0.03 * step) * level
        dx, dy = torch.randn(2, generator=g, dtype=torch.float64) * st
        dr = float(torch.randn(1, generator=g, dtype=torch.float64)) * math.radians(0.3) * level
        if float(torch.rand(1, generator=g)) < 0.1 * (level > 0):
            dx = dx + (float(torch.rand(1, generator=g)) - 0.5) * 1.2 * level
            dy = dy + (float(torch.rand(1, generator=g)) - 0.5) * 1.2 * level
            dr += (float(torch.rand(1, generator=g)) - 0.5) * math.radians(3.0) * level
        N = se2(torch.tensor(float(dx), dtype=torch.float64), torch.tensor(float(dy), dtype=torch.float64),
                torch.tensor(dr, dtype=torch.float64))
        out.append(out[-1] @ (rel @ N))
    return torch.stack(out)


def coverage02(model_m1: Mapper, x: dict, geo4: dict | None = None) -> torch.Tensor:
    """(B, 500, 300) bool: GT-window cells seen by at least one camera at ground level now (0.4 m geometry).
    For re-rendered (virtual) cameras, image regions without source pixels do not count as seen."""
    geo = geo4 if geo4 is not None else model_m1.lift4.geometry(
        x["rig"], (x["images"].shape[-2] // 4, x["images"].shape[-1] // 4))
    K = geo["valid"].shape[2]
    val = geo["valid"][:, :, K // 2]                                                 # (B, N, P), z = 0 anchor
    if x.get("pix_valid") is not None:
        pv = x["pix_valid"].flatten(0, 1).float()                                    # (BN, 1, H, W)
        g = geo["grid"][:, :, K // 2].flatten(0, 1)[:, None].float()                 # (BN, 1, P, 2)
        s = F.grid_sample(pv, g, mode="bilinear", padding_mode="zeros", align_corners=False)
        val = val & (s.view(val.shape) > 0.5)
    v = val.any(1).view(-1, 1, 256, 160).float()
    v = F.interpolate(v, scale_factor=2, mode="nearest")[:, 0]
    return crop_gt(v) > 0.5


@torch.no_grad()
def run_suite(suite_name: str, ckpt: str, out_name: str | None = None, max_clips: int = 0, dev="cuda",
              suite_override: dict | None = None, progress=None, wrap=None) -> dict:
    """wrap: optional callable model -> model applied after loading (e.g. the TensorRT engines of a blend)."""
    suite = dict(SUITES[suite_name]) if suite_name in SUITES else {}
    if suite_override:
        suite.update(suite_override)
    model, kind = load_checkpoint(ckpt, dev)
    if wrap is not None:
        model = wrap(model)
    m1 = model.m1 if kind == "m2" else model
    modes = [m for m in suite.get("modes", ["m1"]) if (m in ("m1", "m3")) or (m == "m2" and kind == "m2")]
    # Mode 1 and Mode 3 are reported for the standalone Stage-1 checkpoint; a Mode-2 checkpoint (whose Mode-1 part
    # was fine-tuned recurrently) reports Mode 2 only, or its internal Mode 1 when the suite has no temporal mode
    if kind == "m2":
        modes = ["m2"] if "m2" in modes else [m for m in modes if m == "m1"]
    if not modes:
        raise ValueError(f"suite {suite_name} has no mode applicable to a {kind} checkpoint")
    sol_id = f"{kind}-{file_sha(Path(ckpt))}"
    out_dir = EVAL_ROOT / suite_name / (out_name or sol_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    variants = suite.get("variants") or {"nominal": None}
    multicam = sorted({c for v in variants.values() if v for c in v.get("real_cams", []) + v.get("dt_cams", [])})
    split = suite.get("split", "eval")
    prep = (getattr(m1.cfg, "extra", None) or {}).get("prep")    # the model's own data preparation
    source = (prep or {}).get("source", "")                        # native-resolution packs (front camera only)
    if split == "holdout":                       # the train clips held out for model selection (train_val_split)
        recs = train_val_split(available("train"))[1]
        recs = [r for r in recs if all(r.frames_path(c).exists() for c in multicam)]
    else:
        recs = available_multicam(split, multicam) if multicam else available(split)
    if source:
        recs = [r for r in recs if r.frames_path(corpus.FRONT, source).exists()]
    if suite.get("rig"):                                           # cross-rig experiments: one mounting variant
        recs = [r for r in recs if r.rig == suite["rig"]]
    recs = recs[:: suite.get("clip_stride", 1)]
    if max_clips:
        recs = recs[:max_clips]
    noise_levels = suite.get("odo_noise_sweep") or [suite.get("odo_noise", 0.0)]
    results = {"suite": suite_name, "solution": sol_id, "ckpt": str(ckpt), "kind": kind, "modes": modes,
               "clips": len(recs), "started": time.time(), "variants": {}}
    if wrap is not None:
        results["model_class"] = type(model).__name__
        results["engines"] = getattr(model, "meta", None)
    t_start = time.time()
    n_done = 0
    n_total = len(recs) * len(variants) * len(noise_levels)
    for vname, vspec in variants.items():
        packs = pack_args(prep)               # {"drop_second": true}: a wide + tele model without its tele camera
        if vspec and vspec.get("drop_second"):
            packs["second"], vspec = "", {k: v for k, v in vspec.items() if k != "drop_second"} or None
        for noise in noise_levels:
            key = vname if len(noise_levels) == 1 else f"{vname}@noise{noise}"
            acc = {m: SegAccumulator(device=dev) for m in modes}
            acc_img = {m: SegAccumulator(device=dev) for m in modes}                 # imagination cells only
            thin = {m: ThinF1Accumulator(device=dev) for m in modes}                 # thin classes, tolerance F1
            beh = {m: BehindScorer(dev) for m in modes if m in ("m2", "m3")}        # the road behind the car
            # a blend keeps two memories behind the car: one of its own maps, one of its recurrent half alone
            beh_rec = BehindScorer(dev) if isinstance(model, BlendMapper) and "m2" in beh else None
            # ... and its two halves are scored on their own, each with its temperature in the blend
            parts = ({"recurrent": model.blend.t_recurrent, "single": model.blend.t_single}
                     if isinstance(model, BlendMapper) and "m2" in modes else {})
            acc_part = {k: SegAccumulator(device=dev) for k in parts}
            beh_xy = BEHIND.centers(dev, torch.float32)
            tc = {m: TCAccumulator() for m in modes}
            tc_gt = TCAccumulator()
            pose = {m: PoseAccumulator() for m in modes if m in ("m2", "m3")}
            timing = {m: 0.0 for m in modes}
            per_clip = []
            for rec in recs:
                frames = list(range(0, rec.T, suite.get("frame_stride", 1)))
                if vspec and vspec.get("real_cams"):
                    ds = MultiCamFrameDataset(rec, vspec["real_cams"], frames, vspec.get("dt_cams"),
                                              vspec.get("max_dt_ms", 20.0))
                    frames = ds.frames
                    if not frames:
                        continue
                    gt_clip = ds.gt
                else:
                    ds = FrameDataset(rec.split, recs=[rec], random_t=False, frames=frames, **packs)
                    frames = [t for _, t in ds.items]
                    gt_clip = ds.clips[0]
                dl = DataLoader(ds, batch_size=16 if not (vspec and vspec.get("real_cams")) else 4, shuffle=False,
                                num_workers=4)
                # one odometry trajectory per clip and noise level, shared by Mode 2 and Mode 3 (fair comparison)
                T_true_clip = se2_from_se3(torch.stack([torch.from_numpy(gt_clip.pose(t)) for t in frames]).to(dev)
                                           .double())
                T_raw_clip = noisy_odometry(T_true_clip.cpu(), noise, int(rec.sha12[:6], 16)).to(dev)
                T_cor2 = [T_raw_clip[0]]
                j_m2 = 0
                seq = {m: [] for m in modes}
                seq_rec = []
                gts, covs, poses, tus, code_list = [], [], [], [], []
                state = None
                clip_acc = {m: SegAccumulator(device=dev) for m in modes}
                clip_part = {k: SegAccumulator(device=dev) for k in parts}
                agg = WorldAggregator(device=dev) if "m3" in modes else None
                geo_cache = {}                    # calibration is constant within a clip: rig-compile once

                def geo_for(rig_, hw, B_):
                    if (B_, hw) not in geo_cache:
                        geo_cache[(B_, hw)] = m1.geometry(rig_, hw)
                    return geo_cache[(B_, hw)]

                for b in dl:
                    x = prepare_eval_rig(b, dev, vspec, prep)
                    codes = x["codes"]
                    code_list.append(codes)
                    lab, seen = labels02(codes)
                    img_hw = tuple(x["images"].shape[-2:])
                    geo_b = geo_for(x["rig"], img_hw, x["images"].shape[0])
                    cov = coverage02(m1, x, geo_b["g4"])
                    P = b["pose"].double()
                    poses.append(P)
                    tus.append(b["t_us"])
                    if "m1" in modes or "m3" in modes:
                        t0 = time.time()
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            out = m1(x["images"], x["rig"], x["pix_valid"], geo_b)
                        prob = torch.softmax(crop_gt(out["logits"]).float(), 1)
                        torch.cuda.synchronize()
                        dtm = time.time() - t0
                        if "m1" in modes:
                            timing["m1"] += dtm
                            pf = upsample_to_fine(prob)
                            acc["m1"].add(pf, codes)
                            thin["m1"].add(pf, codes)
                            clip_acc["m1"].add(pf, codes)
                            _add_imagination(acc_img["m1"], pf, codes, cov)
                            seq["m1"].append(prob.half())
                        if "m3" in modes:
                            seq.setdefault("_m1prob", []).append(prob.half())
                            timing["m3"] += dtm
                    if "m2" in modes:
                        outs = []
                        for i in range(x["images"].shape[0]):
                            xi = {k: (v[i:i + 1] if torch.is_tensor(v) else v) for k, v in x.items()}
                            ri = {k: v[i:i + 1] for k, v in x["rig"].items()}
                            outs.append((xi, ri))
                        for i, (xi, ri) in enumerate(outs):
                            j = j_m2
                            j_m2 += 1
                            if state is None:
                                T_prior, dt = None, torch.zeros(1, device=dev)
                            else:
                                rel_true = torch.linalg.inv(T_true_clip[j]) @ T_true_clip[j - 1]   # prev rig -> cur rig
                                T_prior = (torch.linalg.inv(T_raw_clip[j]) @ T_raw_clip[j - 1]).float()[None]
                                dt = torch.tensor([float(b["t_us"][i] - state["_t_us"]) / 1e6], device=dev)
                            t0 = time.time()
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                o2, st = model.step(xi["images"], ri, None if state is None else state, T_prior, dt,
                                                    xi["pix_valid"], geo=geo_for(ri, img_hw, 1), correct=True)
                            torch.cuda.synchronize()
                            timing["m2"] += time.time() - t0
                            if state is not None and "T_used" in st:
                                Tu = st["T_used"][0].double()
                                pose["m2"].add_step(rel_true, T_prior[0].double(), Tu)
                                T_cor2.append(T_cor2[-1] @ torch.linalg.inv(Tu))           # integrate world pose
                            elif state is not None:
                                T_cor2.append(T_cor2[-1] @ torch.linalg.inv(T_prior[0].double()))
                            st["_t_us"] = float(b["t_us"][i])
                            state = st
                            pr = torch.softmax(crop_gt(o2["logits"]).float(), 1)
                            pf = upsample_to_fine(pr)
                            acc["m2"].add(pf, codes[i:i + 1])
                            thin["m2"].add(pf, codes[i:i + 1])
                            clip_acc["m2"].add(pf, codes[i:i + 1])
                            _add_imagination(acc_img["m2"], pf, codes[i:i + 1], cov[i:i + 1])
                            seq["m2"].append(pr.half())
                            for k, temp in parts.items():
                                pk = upsample_to_fine(torch.softmax(crop_gt(o2[f"logits_{k}"]).float() / temp, 1))
                                acc_part[k].add(pk, codes[i:i + 1])
                                clip_part[k].add(pk, codes[i:i + 1])
                            if beh_rec is not None:
                                seq_rec.append(torch.softmax(crop_gt(o2["logits_recurrent"]).float(), 1).half())
                    gts.append((lab, seen))
                    covs.append(cov)
                P_all = torch.cat(poses).to(dev)
                T_true = se2_from_se3(P_all)
                T_raw = T_raw_clip
                wm = load_worldmap(rec.clip_id, dev) if beh else None      # GT of the road behind the car
                if "m2" in modes and len(T_cor2) == T_true.shape[0]:
                    Tc2 = torch.stack(T_cor2)
                    pose["m2"].add_ate(
                        float((T_raw[:, :2, 2] - T_true[:, :2, 2]).norm(dim=-1).pow(2).mean().sqrt()),
                        float((Tc2[:, :2, 2] - T_true[:, :2, 2]).norm(dim=-1).pow(2).mean().sqrt()))
                    if wm is not None:          # Mode 2 behind the car: its outputs kept in a trail canvas
                        for maps, scorer in ((seq["m2"], beh["m2"]), (seq_rec, beh_rec)):
                            if scorer is None:
                                continue
                            trail = WorldAggregator(device=dev, cfg=AggConfig(register=False, out_tau=0.0))
                            for t in range(len(maps)):
                                trail.update(maps[t][0].float(), Tc2[t])
                                pb, Wb = trail.readout_xy(Tc2[t], beh_xy)
                                scorer.add(pb, Wb, behind_codes(wm, T_true[t]))
                # ---- Mode 3 over the clip (sequential), with the same noisy odometry
                if "m3" in modes:
                    probs = torch.cat(seq.pop("_m1prob"))
                    out3, Tcs = [], []
                    t0, t_beh = time.time(), 0.0
                    for t in range(probs.shape[0]):
                        fused, W, Tc = agg.update(probs[t].float(), T_raw[t])
                        out3.append(fused.half())
                        Tcs.append(Tc)
                        if wm is not None:      # scoring behind the car is not part of Mode 3's time
                            torch.cuda.synchronize()
                            tb = time.time()
                            pb, Wb = agg.readout_xy(Tc, beh_xy, near=False)
                            beh["m3"].add(pb, Wb, behind_codes(wm, T_true[t]))
                            torch.cuda.synchronize()
                            t_beh += time.time() - tb
                        if t > 0:
                            rel_t = torch.linalg.inv(T_true[t]) @ T_true[t - 1]
                            rel_r = torch.linalg.inv(T_raw[t]) @ T_raw[t - 1]
                            rel_c = torch.linalg.inv(Tc) @ Tcs[t - 1]
                            pose["m3"].add_step(rel_t, rel_r, rel_c)
                    torch.cuda.synchronize()
                    timing["m3"] += time.time() - t0 - t_beh
                    Tc_all = torch.stack(Tcs)
                    ate_raw = float((T_raw[:, :2, 2] - T_true[:, :2, 2]).norm(dim=-1).pow(2).mean().sqrt())
                    ate_cor = float((Tc_all[:, :2, 2] - T_true[:, :2, 2]).norm(dim=-1).pow(2).mean().sqrt())
                    pose["m3"].add_ate(ate_raw, ate_cor)
                    seq["m3"] = out3
                    codes_all = torch.cat(code_list)
                    cov_all = torch.cat(covs)
                    for k in range(0, len(out3), 16):
                        pf = upsample_to_fine(torch.stack([o.float() for o in out3[k:k + 16]]))
                        acc["m3"].add(pf, codes_all[k:k + 16])
                        thin["m3"].add(pf, codes_all[k:k + 16])
                        clip_acc["m3"].add(pf, codes_all[k:k + 16])
                        _add_imagination(acc_img["m3"], pf, codes_all[k:k + 16], cov_all[k:k + 16])
                # ---- temporal consistency (consecutive frames at the suite's frame stride)
                labs = torch.cat([g[0] for g in gts])
                seens = torch.cat([g[1] for g in gts])
                for m in modes:
                    preds = torch.cat([p.float().argmax(1) if p.ndim == 4 else p.float().argmax(0)[None]
                                       for p in seq[m]])
                    for t in range(1, preds.shape[0]):
                        rel = torch.linalg.inv(T_true[t]) @ T_true[t - 1]
                        tc[m].add(preds[t - 1], preds[t], rel, seens[t] & seens[t - 1])   # same cells as the label ceiling
                for t in range(1, labs.shape[0]):
                    rel = torch.linalg.inv(T_true[t]) @ T_true[t - 1]
                    tc_gt.add(labs[t - 1], labs[t], rel, seens[t] & seens[t - 1])
                if suite.get("save_preds") and vname == "nominal":
                    _save_preds(out_dir, rec, seq, frames)
                row = {"sha12": rec.sha12, "clip_id": rec.clip_id, "rig": rec.rig, "frames": len(frames)}
                for m in modes:
                    s = clip_acc[m].summary()
                    row[m] = {"mIoU": s["mIoU"], "iou": s["iou"]}
                for k in parts:
                    s = clip_part[k].summary()
                    row[f"part_{k}"] = {"mIoU": s["mIoU"], "iou": s["iou"]}
                per_clip.append(row)
                n_done += 1
                if progress:
                    progress(n_done, n_total)
            vres = {"modes": {}}
            n_frames = sum(r["frames"] for r in per_clip)
            for m in modes:
                s = acc[m].summary()
                s["imagination"] = {"mIoU": acc_img[m].summary()["mIoU"], "cells": acc_img[m].n}
                s["temporal"] = tc[m].summary()
                s["thin_f1"] = thin[m].summary()
                if m in beh and beh[m].seg.frames:
                    s["behind"] = beh[m].summary()
                    if beh_rec is not None and m == "m2":
                        s["behind_recurrent"] = beh_rec.summary()
                if m == "m2" and parts:
                    s["parts"] = {k: a.summary() for k, a in acc_part.items()}
                if m in pose:
                    s["ego_motion"] = pose[m].summary()
                s["time_per_frame_ms"] = 1e3 * timing[m] / max(1, n_frames)
                vres["modes"][m] = s
            vres["gt_temporal"] = tc_gt.summary()
            vres["per_clip"] = per_clip
            results["variants"][key] = vres
    results["wall_s"] = time.time() - t_start
    (out_dir / "results.json").write_text(json.dumps(results, default=float))
    _register(results, out_dir)
    return results


def _add_imagination(acc: SegAccumulator, pf: torch.Tensor, codes: torch.Tensor, cov02: torch.Tensor):
    """Score only GT-seen cells that no camera sees now (coverage upsampled to 0.1 m)."""
    unseen_now = F.interpolate(cov02[:, None].float(), scale_factor=2, mode="nearest")[:, 0] < 0.5
    c = torch.where(unseen_now, codes, torch.full_like(codes, NOT_SEEN))
    acc.add(pf, c)


def _save_preds(out_dir: Path, rec, seq: dict, frames: list[int]):
    d = out_dir / "preds"
    d.mkdir(exist_ok=True)
    arrs = {"frames": np.array(frames, np.int32)}
    for m, lst in seq.items():
        if m.startswith("_") or not lst:
            continue
        p = torch.cat([x if x.ndim == 4 else x[None] for x in lst]).float()       # (T, C, 500, 300)
        conf, cls = p.max(1)
        arrs[f"{m}_cls"] = cls.byte().cpu().numpy()
        arrs[f"{m}_conf"] = (conf * 255).round().byte().cpu().numpy()
    np.savez_compressed(d / f"{rec.sha12}.npz", **arrs)


def _register(results: dict, out_dir: Path):
    row = {"time": time.time(), "suite": results["suite"], "solution": results["solution"], "ckpt": results["ckpt"],
           "dir": str(out_dir), "summary": {}}
    for v, vr in results["variants"].items():
        row["summary"][v] = {m: {"mIoU": s["mIoU"], "ece": s["ece"], "TC": s["temporal"]["TC"],
                                 "img_mIoU": s["imagination"]["mIoU"], "ms": s["time_per_frame_ms"]}
                             for m, s in vr["modes"].items()}
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    with open(EVAL_ROOT / "registry.jsonl", "a") as f:
        f.write(json.dumps(row, default=float) + "\n")
