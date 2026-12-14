#!/usr/bin/env python
"""One long evidence video of the best current setup: many complete evaluation clips, our maps next to the labels.

  python scripts/viz/evidence_video.py [--ckpt runs/blend_v1/ckpt_best.pt] [--ref m1_v2_T] [--color runs/color_v5/ckpt_best.pt]
                                       [--n 20] [--clips sha12,..] [--max-frames 0] [--out ...]

Clips are not picked by hand: all clips of the core suite are ranked by the score of the shown checkpoint, and --n of
them are taken at even steps through that ranking, from the best to the worst.  The maps are computed here exactly as
in the core suite (same frames, noisy odometry, motion correction and trail behind the car); the script compares them
with the predictions saved by the suite and prints the agreement.  The road colour comes from the colour checkpoint,
with vehicles and people masked out of what it observes.

Layout (1920 x 1080, 10 frames per second = real time)
  left    camera with our map painted on the ground (vehicles and people are left unpainted) | the plain camera and the
          score of every frame | scores per class, this clip and all clips
  right   bird's-eye views, forward up, 100 m ahead and 20 m behind the car, 40 m wide, 8 pixels per metre:
          labels | our map (behind the car: from memory) | our road colour
Every clip is rendered to its own segment, so an interrupted run continues where it stopped; the segments are joined
without re-encoding and deleted.  Writes media/videos/evidence__<name>.mp4 (git-ignored: derived from licensed data).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap import paths  # noqa: E402
from tanitmap.data import egomask, objmask  # noqa: E402
from tanitmap.data.batch import prepare_eval_rig  # noqa: E402
from tanitmap.data.datasets import ColorFrameDataset, FrameDataset, available, pack_args  # noqa: E402
from tanitmap.eval.behind import BEHIND, behind_codes, load_worldmap  # noqa: E402
from tanitmap.eval.metrics import MAP_CLASSES, SegAccumulator, upsample_to_fine  # noqa: E402
from tanitmap.eval.runner import EVAL_ROOT, load_checkpoint, noisy_odometry  # noqa: E402
from tanitmap.eval.suites import SUITES  # noqa: E402
from tanitmap.geometry.bev import CLASS_COLORS, CLASS_NAMES, NOT_SEEN, se2_from_se3  # noqa: E402
from tanitmap.geometry.project import unproject  # noqa: E402
from tanitmap.mapping.aggregator import AggConfig, WorldAggregator  # noqa: E402
from tanitmap.models.color import crop_gt01  # noqa: E402
from tanitmap.models.mapper import crop_gt  # noqa: E402
from tanitmap.server import data_api as D  # noqa: E402

W_OUT, H_OUT, FPS = 1920, 1080, 10
BG, PANEL, LINE = (18, 20, 24), (32, 34, 40), (62, 65, 74)
INK, INK2, ACCENT = (238, 238, 240), (165, 168, 178), (90, 190, 255)
PX = 8                                         # bird's-eye pixels per metre
AHEAD, BACK, SIDE = 100, 20, 20                # metres shown ahead, behind and to each side
PW, PH = 2 * SIDE * PX, (AHEAD + BACK) * PX    # 320 x 960
X_BEV, Y_BEV = 924, 64
CAM = (12, 64, 900, 506)                       # x, y, w, h
RAW = (12, 582, 440, 248)
CHART = (464, 582, 448, 248)
TABLE = (12, 842, 900, 230)
LABEL = {"drivable": "Drivable road", "lane-line": "Lane lines", "crosswalk": "Crosswalks", "arrow-text": "Arrows and text",
         "non-drivable-edge": "Road edges", "hatched": "Hatched areas", "sidewalk-verge": "Sidewalk and verge",
         "seen-no-class": "Other ground"}
ALPHA = np.array([0.0, 0.30, 0.75, 0.65, 0.75, 0.70, 0.65, 0.28], np.float32)        # paint strength per class
LUT = np.zeros((256, 3), np.uint8)
LUT[:] = PANEL
for _k, _c in enumerate(CLASS_COLORS):
    LUT[_k] = _c


# ------------------------------------------------------------------------------------------------------- drawing
@lru_cache(maxsize=16)
def font(size: int, bold: bool = False):
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf", size)


@lru_cache(maxsize=4096)
def text_mask(s: str, size: int, bold: bool) -> np.ndarray:
    x0, y0, x1, y1 = font(size, bold).getbbox(s, anchor="ls")
    m = Image.new("L", (max(1, x1 - min(x0, 0) + 1), size + size // 2), 0)
    ImageDraw.Draw(m).text((-min(x0, 0), size), s, 255, font=font(size, bold), anchor="ls")
    return np.asarray(m, np.float32)[..., None] / 255


def text(img, s, x, y, size=16, col=INK, bold=False, right=False):
    """Text with its baseline at y; right=True: x is the right end."""
    m = text_mask(s, size, bold)
    if right:
        x -= m.shape[1]
    y0 = y - size
    h, w = min(m.shape[0], img.shape[0] - y0), min(m.shape[1], img.shape[1] - x)
    r = img[y0:y0 + h, x:x + w]
    r[:] = (r * (1 - m[:h, :w]) + np.array(col, np.float32) * m[:h, :w]).astype(np.uint8)


def bev(ahead: np.ndarray, behind: np.ndarray) -> np.ndarray:
    """RGB rasters at 0.1 m, ahead (1000, 600) and behind (300, 600) the car -> (PH, PW) panel, forward up."""
    c = slice(300 - 10 * SIDE, 300 + 10 * SIDE)
    a = np.concatenate([behind[300 - 10 * BACK:, c], ahead[:10 * AHEAD, c]])
    return cv2.resize(np.ascontiguousarray(a[::-1, ::-1]), (PW, PH), interpolation=cv2.INTER_AREA)


def draw_car(img, x, y):
    """Outline of the car; the rig origin is at (x + PW / 2, y + AHEAD * PX)."""
    cx, cy = x + PW // 2, y + AHEAD * PX
    cv2.rectangle(img, (cx - 8, cy - 29), (cx + 8, cy + 8), (12, 12, 14), -1)
    cv2.rectangle(img, (cx - 8, cy - 29), (cx + 8, cy + 8), (250, 250, 250), 2)
    cv2.line(img, (x, cy), (cx - 12, cy), (250, 250, 250), 1)
    cv2.line(img, (cx + 12, cy), (x + PW - 1, cy), (250, 250, 250), 1)


def chart(scores: list, mean: float) -> tuple[np.ndarray, list[int]]:
    x, y, w, h = CHART
    p = np.full((h, w, 3), BG, np.uint8)
    x0, x1, y0, y1 = 44, w - 10, 34, h - 28
    top = max(0.4, np.ceil(max(scores) * 10) / 10)
    for v in np.arange(0, top + 1e-6, 0.2 if top > 0.5 else 0.1):
        yy = int(y1 - v / top * (y1 - y0))
        cv2.line(p, (x0, yy), (x1, yy), LINE if v == 0 else (40, 43, 50), 1)
        text(p, f"{v:.1f}", x0 - 8, yy + 5, 13, INK2, right=True)
    n = max(1, len(scores) - 1)
    xs = [int(x0 + i / n * (x1 - x0)) for i in range(len(scores))]
    for s in range(0, len(scores), 50):
        text(p, f"{s // FPS} s", min(xs[s], x1 - 26), h - 8, 13, INK2)
    pts = np.array([[a, int(y1 - v / top * (y1 - y0))] for a, v in zip(xs, scores)], np.int32)
    cv2.polylines(p, [pts], False, ACCENT, 2, cv2.LINE_AA)
    text(p, "Score of every frame (mIoU)", 0, 18, 15)
    text(p, f"clip {mean:.3f}", w - 10, 18, 15, INK2, right=True)
    return p, xs


def table(clip_iou: dict, clip_miou: float, ref: dict, n_all: int, frames_gt: set) -> np.ndarray:
    """Scores per class: this clip and the whole suite.  A class without labels in the clip has no clip score."""
    x, y, w, h = TABLE
    p = np.full((h, w, 3), BG, np.uint8)
    for k, (s, xx) in enumerate((("this clip", 330), (f"all {n_all} clips", 452))):
        text(p, s, xx, 18, 14, INK2, right=True)
    text(p, "Colours and scores (IoU)", 0, 18, 15)
    names = [CLASS_NAMES[c] for c in MAP_CLASSES]
    for k, name in enumerate(names):
        yy = 44 + 23 * k
        c = CLASS_NAMES.index(name)
        cv2.rectangle(p, (0, yy - 13), (18, yy + 1), tuple(int(v) for v in CLASS_COLORS[c]), -1)
        text(p, LABEL[name], 28, yy, 15)
        v = clip_iou.get(name)
        text(p, f"{v:.2f}" if name in frames_gt and v is not None else "not in clip", 330, yy, 15,
             INK if name in frames_gt else INK2, right=True)
        text(p, f"{ref['iou'][name]:.2f}", 452, yy, 15, INK2, right=True)
    yy = 44 + 23 * len(names) + 6
    cv2.line(p, (0, yy - 19), (452, yy - 19), LINE, 1)
    text(p, "Mean of the 7 classes", 0, yy, 15, bold=True)
    text(p, f"{clip_miou:.2f}", 330, yy, 15, bold=True, right=True)
    text(p, f"{ref['mIoU']:.2f}", 452, yy, 15, INK2, right=True)
    notes = ["All maps use the front camera only.", "",
             "Labels: made from the whole clip, so they", "also know road the camera sees only later.", "",
             "Our map: made frame by frame, as in the car.", "Behind the car it comes from memory.", "",
             "Vehicles and people stay unpainted in the camera."]
    for k, s in enumerate(notes):
        text(p, s, 500, 42 + 20 * k, 14, INK2)
    return p


# --------------------------------------------------------------------------------------------------------- models
def own_car(sha12: str) -> np.ndarray:
    """(H, W) bool: pixels of the car's own body, for painting.  The stored mask is generous, because it keeps the body
    out of the colour targets; it hides several metres of visible road.  Here the body starts at the sharpest edge of
    the clip's mean image, at most 23 of 270 rows below the stored outline (farther down lies the lower end of a
    visible hood)."""
    J, old = D.jpk(sha12), D.ego_mask(sha12)
    H, W = old.shape
    h, w = H // 2, W // 2
    mean = np.mean([cv2.resize(cv2.cvtColor(J.decode(int(i)), cv2.COLOR_RGB2GRAY), (w, h), interpolation=cv2.INTER_AREA)
                    .astype(np.float32) for i in np.linspace(0, len(J) - 1, 60).round().astype(int)], 0)
    edge = np.abs(cv2.Sobel(cv2.GaussianBlur(mean, (5, 3), 0), cv2.CV_32F, 0, 1, ksize=3))
    top = np.where(old.any(0), old.argmax(0), H)[::2][:w] // 2
    rows = np.arange(h)[:, None]
    lo = max(0, int(top.min()) - 4)
    path = egomask._dp(edge[lo:], ((rows >= top[None] - 2) & (rows <= top[None] + 23))[lo:]) + lo
    path = cv2.resize(path.astype(np.float32)[None], (W, 1), interpolation=cv2.INTER_LINEAR)[0] * 2
    return np.arange(H)[:, None] >= path[None] - 3


@torch.no_grad()
def pixel_ground(sha12: str, hw: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Every camera pixel's ground point as a sampling position in the 0.2 m map window (1, H, W, 2), and the mask of
    pixels that meet the ground inside the window and are not the car itself."""
    rig = D._src_rig(sha12)
    H, W = hw
    v, u = torch.meshgrid(torch.arange(H, device="cuda", dtype=torch.float32),
                          torch.arange(W, device="cuda", dtype=torch.float32), indexing="ij")
    ray = unproject(rig, torch.stack([u, v], -1).view(1, 1, -1, 2))[0, 0]
    T = rig["T"][0, 0]
    d, o = ray @ T[:3, :3].T, T[:3, 3]
    s = -o[2] / d[:, 2]
    p = o + s[:, None] * d
    ok = (d[:, 2] < -1e-3) & (s > 0) & (p[:, 0] >= 0) & (p[:, 0] < 100) & (p[:, 1].abs() < 30)
    g = torch.stack([p[:, 1] / 30, p[:, 0] / 50 - 1], -1).view(1, H, W, 2)      # columns = y, rows = x
    ok = ok.view(H, W) & ~torch.from_numpy(own_car(sha12)).to(ok.device)
    return g.float(), ok


@torch.no_grad()
def run_maps(model, rec, noise: float, n_max: int, dev="cuda", second: bool = True, grounds: dict | None = None) -> dict:
    """The core suite's loop over one clip (tanitmap/eval/runner.py), keeping what the video shows.  second=False leaves
    a model's second camera out (the suite's "drop_second").  grounds: name -> (sampling grid, mask) of every camera
    image the map is painted into (default: "cam", the wide front camera)."""
    prep = (model.m1.cfg.extra or {}).get("prep")
    packs = {**pack_args(prep), **({} if second else {"second": ""})}
    ds = FrameDataset(rec.split, recs=[rec], random_t=False, frames=list(range(rec.T)), **packs)
    frames = [t for _, t in ds.items][:n_max or None]
    ds.items = ds.items[:len(frames)]
    clip = ds.clips[0]
    T_true = se2_from_se3(torch.stack([torch.from_numpy(clip.pose(t)) for t in range(rec.T)]).to(dev).double())
    T_raw = noisy_odometry(T_true.cpu(), noise, int(rec.sha12[:6], 16)).to(dev)
    wm, xy = load_worldmap(rec.clip_id, dev), BEHIND.centers(dev, torch.float32)
    trail = WorldAggregator(device=dev, cfg=AggConfig(register=False, out_tau=0.0))
    if grounds is None:
        J = D.jpk(rec.sha12)
        grounds = {"cam": pixel_ground(rec.sha12, (J.header["height"], J.header["width"]))}
    acc = SegAccumulator(device=dev)
    out = {"frames": frames, "map": [], "map02": [], "gt": [], "back": [], "back_gt": [], "score": [], "has2": [],
           **{k: [] for k in grounds}}
    state, geo, Tc, t_us = None, None, T_raw[0], 0.0
    for b in DataLoader(ds, batch_size=8, num_workers=3):
        x = prepare_eval_rig(b, dev, None, prep)
        out["has2"] += b["has2"].tolist() if "has2" in b else [False] * len(b["t"])
        if geo is None:
            with torch.autocast("cuda", dtype=torch.bfloat16):                  # the precision of the core suite's Mode 2
                geo = model.m1.geometry({k: v[:1] for k, v in x["rig"].items()}, tuple(x["images"].shape[-2:]))
        for i in range(x["images"].shape[0]):
            t = int(b["t"][i])
            j = frames.index(t)
            if state is None:
                Tp, dt = None, torch.zeros(1, device=dev)
            else:
                Tp = (torch.linalg.inv(T_raw[t]) @ T_raw[frames[j - 1]]).float()[None]
                dt = torch.tensor([(float(b["t_us"][i]) - t_us) / 1e6], device=dev)
            pv = x["pix_valid"][i:i + 1] if torch.is_tensor(x["pix_valid"]) else None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o, st = model.step(x["images"][i:i + 1], {k: v[i:i + 1] for k, v in x["rig"].items()}, state, Tp, dt, pv,
                                   geo=geo)
            if state is not None:
                Tc = Tc @ torch.linalg.inv(st["T_used"][0].double())
            state, t_us = st, float(b["t_us"][i])
            pr = torch.softmax(crop_gt(o["logits"]).float(), 1)
            pf, codes = upsample_to_fine(pr), x["codes"][i:i + 1]
            acc.add(pf, codes)
            one = SegAccumulator(device=dev)
            one.add(pf, codes)
            trail.update(pr[0], Tc)
            pb, wb = trail.readout_xy(Tc, xy)
            back = F.interpolate(pb[None].float(), scale_factor=2, mode="bilinear", align_corners=False)[0].argmax(0)
            back[F.interpolate(wb[None].float(), scale_factor=2, mode="nearest")[0, 0] <= 0.05] = NOT_SEEN
            for k, (ground, on_map) in grounds.items():
                cam = F.grid_sample(pr, ground, mode="bilinear", padding_mode="border", align_corners=False)[0].argmax(0)
                cam[~on_map] = NOT_SEEN
                out[k].append(cam.byte().cpu().numpy())
            for k, v in (("map", pf[0].argmax(0)), ("map02", pr[0].argmax(0)), ("gt", codes[0]), ("back", back),
                         ("back_gt", behind_codes(wm, T_true[t]) if wm is not None else torch.full_like(back, NOT_SEEN))):
                out[k].append(v.byte().cpu().numpy())
            out["score"].append(one.summary()["mIoU"])
    s = out["sum"] = acc.summary()
    out["iou"], out["mIoU"] = s["iou"], s["mIoU"]
    return out


@torch.no_grad()
def run_color(model, rec, n_max: int, dev="cuda") -> dict:
    """frame -> road colour panel, shown where the colour model sees paved road."""
    ds = ColorFrameDataset("eval", recs=[rec], random_t=False, frames=list(range(n_max or rec.T)), objmask=True)
    prep = (model.cfg.extra or {}).get("prep")
    empty = np.full((300, 600, 3), PANEL, np.uint8)
    out = {}
    for b in DataLoader(ds, batch_size=4, num_workers=3):
        x = prepare_eval_rig(b, dev, None, prep)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(x["images"], x["rig"], x["pix_valid"], obs_valid=x["obs_valid"])
        rgb = (crop_gt01(o["rgb"]).float().clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        road = (crop_gt01(o["road"]).float()[:, 0] >= 0.5).cpu().numpy()
        for i in range(rgb.shape[0]):
            a = rgb[i].copy()
            a[~road[i]] = PANEL
            out[int(b["t"][i])] = bev(a, empty)
    return out


# ------------------------------------------------------------------------------------------------------- segments
def writer(path: Path):
    wr = imageio_ffmpeg.write_frames(str(path), (W_OUT, H_OUT), fps=FPS, codec="libx264", pix_fmt_out="yuv420p",
                                     macro_block_size=1, output_params=["-crf", "19", "-preset", "medium", "-g", "30"])
    wr.send(None)
    return wr


def card(path: Path, title: str, lines: list, seconds: float, rows: list | None = None):
    """A still card: title, text lines ('' = gap, '# ..' = heading) and an optional table of string rows."""
    fr = np.full((H_OUT, W_OUT, 3), BG, np.uint8)
    text(fr, title, 120, 150, 46, bold=True)
    y = 230 + (46 * len(rows) + 30 if rows else 0)            # the table comes first
    for s in lines:
        if s.startswith("# "):
            text(fr, s[2:], 120, y, 28, ACCENT, bold=True)
        elif s:
            text(fr, s, 120, y, 26)
        y += 44 if s else 24
    for r, row in enumerate(rows or []):
        yy = 230 + 46 * r
        text(fr, row[0], 120, yy, 26, INK2 if r == 0 else INK, bold=r == 1)
        for k, v in enumerate(row[1:]):
            text(fr, v, 900 + 260 * k, yy, 26, INK2 if r == 0 else INK, bold=r == 1, right=True)
        cv2.line(fr, (120, yy + 14), (900 + 260 * (len(row) - 2), yy + 14), LINE, 1)
    wr = writer(path)
    for _ in range(int(seconds * FPS)):
        wr.send(fr.tobytes())
    wr.close()


def render_clip(path: Path, rec, M: dict, C: dict, head: str, ref: dict, n_all: int):
    J, masks = D.jpk(rec.sha12), objmask.load(rec.sha12)
    hw = (J.header["height"], J.header["width"])
    present = {CLASS_NAMES[c] for c in MAP_CLASSES if any((g == c).any() for g in M["gt"])}
    base = np.full((H_OUT, W_OUT, 3), BG, np.uint8)
    text(base, head, 12, 40, 22, bold=True)
    x, y, w, h = CHART
    base[y:y + h, x:x + w], xs = chart(M["score"], M["mIoU"])
    x, y, w, h = TABLE
    base[y:y + h, x:x + w] = table(M["iou"], M["mIoU"], ref, n_all, present)
    for k, s in enumerate(("Labels", "Our map", "Our road colour")):
        text(base, s, X_BEV + k * (PW + 12), 50, 20, bold=True)
    text(base, "Bird's-eye views: 100 m ahead, 20 m behind the car, 40 m wide. Dark = no data.", X_BEV, Y_BEV + PH + 28, 15, INK2)
    wr = writer(path)
    for i, t in enumerate(M["frames"]):
        fr = base.copy()
        img = J.decode(t)
        lab = M["cam"][i].copy()
        if masks is not None:
            lab[objmask.rasterise(masks, t, hw, J.header["scale"], J.header.get("crop_top") or 0) > 0] = NOT_SEEN
        a = np.where(lab < 8, ALPHA[np.minimum(lab, 7)], 0.0)[..., None]
        painted = (img * (1 - a) + LUT[lab] * a).astype(np.uint8)
        for (x, y, w, h), im in ((CAM, painted), (RAW, img)):
            fr[y:y + h, x:x + w] = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(fr, (CAM[0], CAM[1]), (CAM[0] + 236, CAM[1] + 30), BG, -1)
        text(fr, "Camera with our map", CAM[0] + 10, CAM[1] + 21, 17)
        cv2.rectangle(fr, (RAW[0], RAW[1]), (RAW[0] + 84, RAW[1] + 26), BG, -1)
        text(fr, "Camera", RAW[0] + 8, RAW[1] + 19, 15)
        x, y, w, h = CHART
        cv2.line(fr, (x + xs[i], y + 34), (x + xs[i], y + h - 28), INK, 1)
        panels = (bev(LUT[M["gt"][i]], LUT[M["back_gt"][i]]), bev(LUT[M["map"][i]], LUT[M["back"][i]]), C[t])
        for k, p in enumerate(panels):
            x = X_BEV + k * (PW + 12)
            fr[Y_BEV:Y_BEV + PH, x:x + PW] = p
            for m in (20, 40, 60, 80):
                yy = Y_BEV + (AHEAD - m) * PX
                cv2.line(fr, (x, yy), (x + 8, yy), INK, 1)
                text(fr, f"{m} m", x + 12, yy + 5, 12)
            draw_car(fr, x, Y_BEV)
        x = X_BEV + 2 * (PW + 12)
        for k, s in enumerate(("Colour of the road without", "vehicles. Ahead of the car", "only: no memory yet.")):
            text(fr, s, x + 16, Y_BEV + AHEAD * PX + 60 + 22 * k, 15, INK2)
        text(fr, f"{t / FPS:4.1f} s", 912, 40, 20, INK2, right=True)
        wr.send(fr.tobytes())
    wr.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/blend_v1/ckpt_best.pt")
    ap.add_argument("--ref", default="m1_v2_T,m2_v4", help="core results shown beside it on the last card")
    ap.add_argument("--color", default="runs/color_v5/ckpt_best.pt")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--clips", default="", help="comma-separated sha12 instead of the ranked selection")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    name = Path(a.ckpt).parent.name
    res = {n: json.loads((EVAL_ROOT / "core" / n / "results.json").read_text())["variants"]["nominal"]
           for n in [name] + [r for r in a.ref.split(",") if r]}
    mode = next(iter(res[name]["modes"]))
    ref = res[name]["modes"][mode]
    rank = sorted(res[name]["per_clip"], key=lambda r: -r[mode]["mIoU"])
    pos = {r["sha12"]: i for i, r in enumerate(rank)}
    ids = (a.clips.split(",") if a.clips else
           [rank[i]["sha12"] for i in np.unique(np.linspace(0, len(rank) - 1, a.n).round().astype(int))])
    out = Path(a.out) if a.out else paths.MEDIA / "videos" / f"evidence__{name}.mp4"
    tmp = paths.ROOT / "cache" / f"segments_{out.stem}"
    tmp.mkdir(parents=True, exist_ok=True)
    recs = {r.sha12: r for r in available("eval")}
    model, colour = load_checkpoint(str(paths.ROOT / a.ckpt))[0], load_checkpoint(str(paths.ROOT / a.color))[0]

    segs = [tmp / "000_intro.mp4"]
    card(segs[0], "Road maps from the front camera: best current setup", [
        f"{len(ids)} complete clips, each about 20 seconds, in real time.", "",
        "# How the clips were chosen",
        f"All {len(rank)} evaluation clips were ranked by the score of our map.",
        ("These clips were chosen by hand." if a.clips else
         f"This video takes {len(ids)} of them at even steps through that ranking, from the best to the worst."),
        "None of the evaluation clips was used for training.", "",
        "# What you see",
        "Left: the camera with our map painted on the road, the plain camera, and the scores.",
        "Right: the labels, our map, and our road colour, seen from above.",
        "The maps are made under the same conditions as in our tests, including errors in the car's motion data.", "",
        "# Setup",
        "Road classes: the combined map (memory model close to the car, single-frame model farther ahead).",
        "Road colour: the colour model, with vehicles and people masked out."], 9)
    index, t0, agree = [], 9.0, []
    for k, sha in enumerate(ids):
        seg = tmp / f"{k + 1:03d}_{sha}.mp4"
        segs.append(seg)
        meta = seg.with_suffix(".json")
        if not meta.exists():
            rec = recs[sha]
            M = run_maps(model, rec, SUITES["core"].get("odo_noise", 1.0), a.max_frames)
            saved = EVAL_ROOT / "core" / name / "preds" / f"{sha}.npz"
            same = None
            if saved.exists():
                z = np.load(saved)
                row = {int(t): i for i, t in enumerate(z["frames"])}
                cls = z[f"{mode}_cls"]
                same = float(np.mean([(cls[row[t]] == m).mean() for t, m in zip(M["frames"], M["map02"])]))
            head = f"Clip {k + 1} of {len(ids)}: rank {pos[sha] + 1} of {len(rank)}, score {M['mIoU']:.2f}"
            render_clip(seg, rec, M, run_color(colour, rec, a.max_frames), head, ref, len(rank))
            meta.write_text(json.dumps({"sha12": sha, "rank": pos[sha] + 1, "mIoU": M["mIoU"], "frames": len(M["frames"]),
                                        "suite_mIoU": rank[pos[sha]][mode]["mIoU"], "same_as_suite": same}))
        m = json.loads(meta.read_text())
        index.append({**m, "start_s": t0})
        t0 += m["frames"] / FPS
        agree.append(m["same_as_suite"])
        print(f"{k + 1}/{len(ids)} {sha} starts {int(index[-1]['start_s'] // 60)}:{index[-1]['start_s'] % 60:04.1f}  "
              f"mIoU {m['mIoU']:.4f} (suite {m['suite_mIoU']:.4f})  same cells as suite {m['same_as_suite']}", flush=True)

    def row(title, n):
        md = res[n]["modes"]
        s = md[next(iter(md))]
        b = s.get("behind")
        return [title, f"{s['mIoU']:.3f}", f"{s['iou']['lane-line']:.3f}", f"{s['iou']['drivable']:.3f}",
                f"{b['mIoU']:.3f}" if b else "none"]
    weak = sorted(((v, c) for c, v in ref["iou"].items() if CLASS_NAMES.index(c) in MAP_CLASSES))[:3]
    far = list(ref["by_range"].items())
    titles = {"m1_v2_T": "Single-frame model alone", "m2_v4": "Memory model alone"}
    segs.append(tmp / "999_summary.mp4")
    card(segs[-1], f"Results on all {len(rank)} evaluation clips", [
        "Scores are intersection over union (IoU): 1 is a perfect match with the labels.", "",
        "# Where it is still weak",
        "Classes: " + ", ".join(f"{LABEL[c].lower()} ({v:.2f})" for v, c in weak) + ".",
        f"Distance: the score falls from {far[0][1]['mIoU']:.2f} ({far[0][0]}) to {far[-1][1]['mIoU']:.2f} ({far[-1][0]}).",
        ""],
         10, [["", "All classes", "Lane lines", "Drivable", "Behind car"], row("Combined map (this video)", name)]
         + [row(titles.get(n, n), n) for n in res if n != name])
    lst = tmp / "list.txt"
    lst.write_text("".join(f"file '{s}'\n" for s in segs))
    part = out.with_suffix(".part.mp4")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", "-movflags", "+faststart", str(part)], check=True)
    part.replace(out)
    out.with_suffix(".json").write_text(json.dumps({"ckpt": a.ckpt, "color": a.color, "clips": index}, indent=1))
    for f in segs + [s.with_suffix(".json") for s in segs[1:-1]] + [lst]:
        f.unlink()
    tmp.rmdir()
    print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB)", flush=True)


if __name__ == "__main__":
    main()
