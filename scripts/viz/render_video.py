#!/usr/bin/env python
"""Overlay video of one clip from saved evaluation predictions (1920 x 1080, H.264).

  python scripts/viz/render_video.py --clip <sha12> [--src core | <suite>/<solution>] [--mode m2] [--fps 10]

Layout
  top     camera with the chosen mode's map painted into the image (ground-plane ray casting per pixel) |
          bird's-eye views: labels (SAM 3), Mode 1, Mode 2, Mode 3 (forward up, 0.25 m / px)
  bottom  real map (camera pixels on the ground plane) | real map + prediction | real map + labels |
          per-frame mIoU of every mode with the time cursor
Writes media/videos/<sha12>__<suite>__<solution>.mp4 (git-ignored: derived from licensed data).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap import paths  # noqa: E402
from tanitmap.geometry.bev import CLASS_COLORS, CLASS_NAMES  # noqa: E402
from tanitmap.geometry.project import unproject  # noqa: E402
from tanitmap.server import data_api as D  # noqa: E402

W_OUT, H_OUT = 1920, 1080
FONT = cv2.FONT_HERSHEY_DUPLEX
BG = (18, 20, 24)
MODE_COL = {"m1": (255, 170, 60), "m2": (90, 220, 120), "m3": (120, 160, 255)}     # RGB
LUT = np.zeros((256, 3), np.uint8)
for k, c in enumerate(CLASS_COLORS):
    LUT[k] = c
LUT[255] = (32, 34, 40)


def resolve_sources(src: str, sha12: str) -> dict:
    """mode -> source id.  src: a suite name (newest source of that suite per mode, e.g. Mode 1/3 from the Stage-1
    solution and Mode 2 from the Stage-2 solution) or comma-separated '<suite>/<solution>' ids."""
    cands = [s for s in D.pred_sources() if sha12 in s["clips"]]
    if "/" in src:
        ids = src.split(",")
        cands = [s for s in cands if s["id"] in ids]
    else:
        cands = [s for s in cands if s["suite"] == src] or cands
    if not cands:
        raise SystemExit(f"no saved predictions for clip {sha12} ({src})")
    cands.sort(key=lambda s: (paths.RUNS / "eval" / s["id"] / "preds" / f"{sha12}.npz").stat().st_mtime)
    out = {}
    for s in cands:                                   # newest wins per mode
        z = D._pred_npz(s["id"], sha12)
        for m in ("m1", "m2", "m3"):
            if z is not None and f"{m}_cls" in z:
                out[m] = s["id"]
    return out


@torch.no_grad()
def pixel_to_cell(sha12: str, hw: tuple[int, int]) -> np.ndarray:
    """(H, W) int32 flat index into the 500 x 300 prediction raster for every image pixel whose ray meets the
    ground inside the map window; -1 elsewhere (sky, ego body, outside)."""
    rig = D._src_rig(sha12)
    H, W = hw
    v, u = torch.meshgrid(torch.arange(H, device="cuda", dtype=torch.float32),
                          torch.arange(W, device="cuda", dtype=torch.float32), indexing="ij")
    uv = torch.stack([u, v], -1).view(1, 1, -1, 2)
    ray = unproject(rig, uv)[0, 0]                                            # camera frame
    T = rig["T"][0, 0]
    d = ray @ T[:3, :3].T
    o = T[:3, 3]
    s = -o[2] / d[:, 2]
    p = o + s[:, None] * d
    ok = (d[:, 2] < -1e-3) & (s > 0) & (p[:, 0] >= 0) & (p[:, 0] < 100) & (p[:, 1].abs() < 30)
    row = (p[:, 0] / 0.2).long().clamp(0, 499)
    col = ((p[:, 1] + 30) / 0.2).long().clamp(0, 299)
    idx = torch.where(ok, row * 300 + col, torch.full_like(row, -1)).view(H, W).cpu().numpy().astype(np.int32)
    idx[D.ego_mask(sha12)] = -1
    return idx


def bev_rgb(cls: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """raw-raster class map -> display (forward up, left on the left) RGB at size (w, h)."""
    return cv2.resize(LUT[cls[::-1, ::-1]], size, interpolation=cv2.INTER_NEAREST)


def paint_camera(img: np.ndarray, cls: np.ndarray, idx: np.ndarray) -> np.ndarray:
    lab = np.where(idx >= 0, cls.reshape(-1)[np.clip(idx, 0, None)], 255)
    col = LUT[lab].astype(np.float32)
    alpha = np.where((lab >= 2) & (lab <= 7), 0.6, np.where(lab == 1, 0.28, 0.0))[..., None]
    return (img * (1 - alpha) + col * alpha).astype(np.uint8)


def overlay_bev(real_rgba: np.ndarray, cls: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    base = cv2.resize(real_rgba[::-1, ::-1, :3], size, interpolation=cv2.INTER_AREA).astype(np.float32)
    lab = cv2.resize(cls[::-1, ::-1], size, interpolation=cv2.INTER_NEAREST)
    col = LUT[lab].astype(np.float32)
    alpha = np.where((lab >= 2) & (lab <= 7), 0.65, np.where(lab == 1, 0.22, 0.0))[..., None]
    return (base * (1 - alpha) + col * alpha).astype(np.uint8)


def text(img, s, xy, scale=0.55, col=(235, 235, 235), th=1):
    cv2.putText(img, s, xy, FONT, scale, col, th, cv2.LINE_AA)


def plot_panel(w: int, h: int, iou: dict, frames: list[int], t: int, modes: list[str]) -> np.ndarray:
    p = np.full((h, w, 3), BG, np.uint8)
    x0, x1, y0, y1 = 60, w - 20, 40, h - 45
    cv2.rectangle(p, (x0, y0), (x1, y1), (70, 72, 80), 1)
    for v in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = int(y1 - v * (y1 - y0))
        cv2.line(p, (x0, y), (x1, y), (45, 47, 54), 1)
        text(p, f"{v:.2f}", (8, y + 5), 0.42, (160, 160, 170))
    n = max(1, len(frames) - 1)
    for m in modes:
        vals = iou.get(m)
        if not vals:
            continue
        pts = [(int(x0 + i / n * (x1 - x0)), int(y1 - v * (y1 - y0))) for i, v in enumerate(vals) if v is not None]
        if len(pts) > 1:
            cv2.polylines(p, [np.array(pts, np.int32)], False, MODE_COL[m], 2, cv2.LINE_AA)
    if t in frames:
        xc = int(x0 + frames.index(t) / n * (x1 - x0))
        cv2.line(p, (xc, y0), (xc, y1), (240, 240, 240), 1)
    text(p, "per-frame mIoU (7 map classes) vs. SAM 3 labels", (x0, 26), 0.55)
    lx = x0
    for m in modes:
        if iou.get(m):
            cv2.line(p, (lx, h - 22), (lx + 26, h - 22), MODE_COL[m], 3)
            vv = [v for v in iou[m] if v is not None]
            text(p, f"{m.upper()}  mean {np.mean(vv):.3f}" if vv else m.upper(), (lx + 32, h - 16), 0.5)
            lx += 230
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--src", default="core")
    ap.add_argument("--mode", default="")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    sha = a.clip
    srcs = resolve_sources(a.src, sha)
    Z = {m: D._pred_npz(s, sha) for m, s in srcs.items()}
    modes = [m for m in ("m1", "m2", "m3") if m in Z]
    mode = a.mode if a.mode in modes else ("m2" if "m2" in modes else modes[0])
    frames = Z[mode]["frames"].tolist()
    fidx = {m: {int(t): i for i, t in enumerate(Z[m]["frames"].tolist())} for m in modes}

    def cls_at(m, t):
        i = fidx[m].get(int(t))
        return None if i is None else Z[m][f"{m}_cls"][i]

    iou = {"frames": frames}
    for m in modes:                                    # per-frame mIoU from the source that holds the mode
        fi = D.per_frame_iou(srcs[m], sha)
        pos = {int(t): i for i, t in enumerate(fi.get("frames", []))}
        iou[m] = [fi[m][pos[t]] if t in pos and m in fi else None for t in frames]
    J = D.jpk(sha)
    H, W = J.header["height"], J.header["width"]
    idx = pixel_to_cell(sha, (H, W))
    tag = a.src.replace("/", "__").replace(",", "+")
    out = Path(a.out) if a.out else paths.MEDIA / "videos" / f"{sha}__{tag}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    import imageio_ffmpeg

    wr = imageio_ffmpeg.write_frames(str(out), (W_OUT, H_OUT), fps=a.fps, codec="libx264", pix_fmt_out="yuv420p", macro_block_size=1,
                                     output_params=["-crf", "19", "-preset", "medium", "-movflags", "+faststart"])
    wr.send(None)
    rec = D.rec(sha)
    sel = frames[: a.max_frames] if a.max_frames else frames
    for i, t in enumerate(sel):
        fr = np.full((H_OUT, W_OUT, 3), BG, np.uint8)
        img = J.decode(t)                                        # RGB
        pc = cls_at(mode, t)
        cam = cv2.resize(paint_camera(img, pc, idx), (960, 540), interpolation=cv2.INTER_AREA)
        fr[0:540, 0:960] = cam
        text(fr, f"{rec.clip_id[:8]}  rig {rec.rig}  t = {t / 10:5.1f} s   camera + {mode.upper()} map", (14, 28), 0.6)
        # BEV panels
        gt = D.codes(sha, t)
        g02 = cv2.resize(gt, (300, 500), interpolation=cv2.INTER_NEAREST)
        panels = [("labels (SAM 3)", g02)] + [(f"Mode {m[1]}", cls_at(m, t)) for m in modes
                                               if cls_at(m, t) is not None]
        for k, (name, c) in enumerate(panels[:4]):
            x = 960 + k * 240
            fr[56:456, x:x + 240] = bev_rgb(c, (240, 400))
            cv2.rectangle(fr, (x, 56), (x + 239, 455), (60, 62, 70), 1)
            text(fr, name, (x + 8, 44), 0.55)
            mk = {"Mode 1": "m1", "Mode 2": "m2", "Mode 3": "m3"}.get(name)
            if mk and iou.get(mk) and iou[mk][i] is not None:
                text(fr, f"mIoU {iou[mk][i]:.3f}", (x + 8, 478), 0.5, MODE_COL[mk])
            # ego marker (bottom centre = rig origin)
            cv2.drawMarker(fr, (x + 120, 455), (255, 255, 255), cv2.MARKER_TRIANGLE_UP, 12, 2)
        # legend
        lx = 968
        for c in range(1, 8):
            cv2.rectangle(fr, (lx, 500), (lx + 14, 514), tuple(int(v) for v in CLASS_COLORS[c]), -1)
            text(fr, CLASS_NAMES[c].replace("non-drivable-edge", "edge").replace("sidewalk-verge", "sidewalk"),
                 (lx + 18, 512), 0.4)
            lx += 135
        # bottom: real maps
        realc = D.ortho_frame(sha, t)                                 # raw raster RGBA (RGB order), 1000 x 600
        size = (324, 540)
        fr[540:1080, 0:324] = cv2.resize(realc[::-1, ::-1, :3], size, interpolation=cv2.INTER_AREA)
        pc_f = cv2.resize(pc, (600, 1000), interpolation=cv2.INTER_NEAREST)
        fr[540:1080, 324:648] = overlay_bev(realc, pc_f, size)
        fr[540:1080, 648:972] = overlay_bev(realc, gt, size)
        for k, name in enumerate(("real map (camera pixels)", f"real map + {mode.upper()}", "real map + labels")):
            text(fr, name, (k * 324 + 8, 562), 0.5)
        fr[540:1080, 972:1920] = plot_panel(948, 540, iou, frames, t, modes)
        wr.send(np.ascontiguousarray(fr).tobytes())
        if i % 50 == 0:
            print(f"frame {i}/{len(sel)}", flush=True)
    wr.close()
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
