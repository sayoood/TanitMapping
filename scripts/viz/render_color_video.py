#!/usr/bin/env python
"""Colour-map video of one clip: the road-surface colour model against the classic real map (1920 x 1080, H.264).

  python scripts/viz/render_color_video.py --clip <sha12> [--ckpt runs/color_v2/ckpt_best.pt] [--fps 10]
                                           [--post paint_guard] [--layout zoom]

Runs the colour checkpoint on every frame of the clip (recorded front camera, as the 'nominal' variant of
scripts/eval/eval_color.py) and scores each frame against the de-occluded colour target with tanitmap.eval.color.
Layout
  top     front camera | per-frame colour error (L1, grey levels) of the model and of the real map, on all target
          cells and on target cells covered by something else right now (occluded), with the time cursor
  bottom  bird's-eye views, forward up, ego at the bottom centre, 100 m ahead x 60 m wide:
          real map (current frame on the ground, gaps = mean colour) | colour model | target (whole-clip mosaic of
          the paved road) | model error against the target | where the model takes the camera pixel (white) or
          fills in (black).  With a head-2 checkpoint the model and trust panels show the predicted paved road
          only; the real map is shown as it is.
--layout zoom: camera and error chart on the left; real map | colour model | target on the right, 48 m ahead x 20 m
wide at 0.05 m per pixel (the full layout's 0.2 m per pixel makes 0.15 m lane lines sub-pixel in every panel).
Writes media/videos/<sha12>__color__<name>[__<post>][__zoom].mp4 (git-ignored: derived from licensed data).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap import paths  # noqa: E402
from tanitmap.data.batch import prepare_eval_rig  # noqa: E402
from tanitmap.data.colormap import has_colormap  # noqa: E402
from tanitmap.data.datasets import ColorFrameDataset, available  # noqa: E402
from tanitmap.eval.color import ColorAccumulator, naive_realmap  # noqa: E402
from tanitmap.eval.runner import load_checkpoint  # noqa: E402
from tanitmap.models.color import crop_gt01, post_rgb  # noqa: E402
from tanitmap.server import data_api as D  # noqa: E402

W_OUT, H_OUT = 1920, 1080
FONT = cv2.FONT_HERSHEY_DUPLEX
BG = (25, 25, 25)                                   # dark chart surface
INK = (239, 239, 239)                               # primary text
INK2 = (156, 156, 156)                              # secondary text
GRID = (48, 48, 48)
NO_TARGET = (40, 40, 40)                            # cells without a colour target
SERIES = {"model": (51, 140, 237), "real": (231, 102, 36)}       # RGB: categorical slots 1 (blue) and 2 (orange)
PW, PH = 300, 500                                   # bird's-eye panel: 0.2 m per pixel
ERR_MAX = 64.0                                      # grey levels at the top of the error ramp


def _ramp() -> np.ndarray:
    """256-entry single-hue (blue) ramp for the error map: dark for small errors, light for large ones."""
    stops = np.array([[14, 61, 126], [27, 100, 190], [51, 140, 237], [132, 185, 243], [204, 227, 253]], np.float32)
    x = np.linspace(0, 1, len(stops))
    t = np.linspace(0, 1, 256)
    return np.stack([np.interp(t, x, stops[:, c]) for c in range(3)], 1).round().astype(np.uint8)


RAMP = _ramp()


def disp(x: np.ndarray) -> np.ndarray:
    """GT raster (row 0 nearest, col 0 right) at 0.1 m -> display panel (forward up, left on the left) at 0.2 m."""
    return cv2.resize(np.ascontiguousarray(x[::-1, ::-1]), (PW, PH), interpolation=cv2.INTER_AREA)


ZX, ZY, ZS = 48.0, 10.0, 2              # zoom layout: 0-48 m ahead, +-10 m, each 0.1 m cell drawn as ZS x ZS px
ZPW, ZPH = int(2 * ZY * 10) * ZS, int(ZX * 10) * ZS


def dispz(x: np.ndarray) -> np.ndarray:
    """GT raster at 0.1 m -> zoom panel (forward up, left on the left), 0.05 m per pixel, no smoothing."""
    c0, c1 = 300 - int(ZY * 10), 300 + int(ZY * 10)
    z = np.ascontiguousarray(x[:int(ZX * 10), c0:c1][::-1, ::-1])
    return cv2.resize(z, (ZPW, ZPH), interpolation=cv2.INTER_NEAREST)


def to_u8(t: torch.Tensor) -> np.ndarray:
    return (t.float().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()


def text(img, s, xy, scale=0.5, col=INK, th=1):
    cv2.putText(img, s, xy, FONT, scale, col, th, cv2.LINE_AA)


def error_map(pred: np.ndarray, tgt: np.ndarray, w: np.ndarray) -> np.ndarray:
    e = np.abs(pred.astype(np.float32) - tgt.astype(np.float32)).mean(-1)
    out = RAMP[np.clip(e / ERR_MAX * 255, 0, 255).astype(np.uint8)]
    out[w == 0] = NO_TARGET
    return out


@torch.no_grad()
def run_clip(model, rec, dev, batch: int, post: str = "none", zoom: bool = False, objmask: bool = False) -> list[dict]:
    """Every frame of the clip -> display panels and per-frame errors.  objmask: keep the object boxes of the obstacle
    tracks out of the colour observation (the real-map panel stays the plain camera projection)."""
    ds = ColorFrameDataset("eval", recs=[rec], random_t=False, frames=list(range(rec.T)), objmask=objmask)
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=4)
    prep = (model.cfg.extra or {}).get("prep")
    out_frames = []
    for b in dl:
        x = prepare_eval_rig(b, dev, None, prep)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x["images"], x["rig"], x["pix_valid"], obs_valid=x["obs_valid"])
        obs = crop_gt01(out.get("obs_unmasked", out["obs"]))
        pred = crop_gt01(post_rgb(out, post)).float()
        naive = naive_realmap(obs)
        tgt = b["rgb_t"].to(dev).float() / 255
        w = b["rgb_w"].to(dev).float()[:, None] / 255
        gate = crop_gt01(out["gate"]).float()
        road = crop_gt01(out["road"]).float() if "road" in out else None
        for i in range(pred.shape[0]):
            acc = {}
            for k, p in (("model", pred[i:i + 1]), ("real", naive[i:i + 1])):
                a = ColorAccumulator(dev)
                a.add(p, tgt[i:i + 1], w[i:i + 1], obs[i:i + 1])
                acc[k] = a.summary()
            t_np = b["rgb_t"][i].permute(1, 2, 0).numpy()
            w_np = b["rgb_w"][i].numpy()
            if zoom:                               # real map | model | target at 0.05 m per pixel
                p_z, t_z, n_z = dispz(to_u8(pred[i])), dispz(t_np), dispz(to_u8(naive[i]))
                t_z[dispz(w_np) == 0] = NO_TARGET
                if road is not None:
                    p_z[dispz((road[i, 0].clamp(0, 1) * 255).round().byte().cpu().numpy()) < 128] = NO_TARGET
                out_frames.append({"t": int(b["t"][i]), "real": n_z, "model": p_z, "target": t_z,
                                   "L1": {k: acc[k]["all"]["L1"] for k in acc},
                                   "L1_occ": {k: acc[k]["occluded"]["L1"] for k in acc}})
                continue
            p_d, t_d = disp(to_u8(pred[i])), disp(t_np)
            w_d = cv2.resize(np.ascontiguousarray(w_np[::-1, ::-1]), (PW, PH), interpolation=cv2.INTER_NEAREST)
            tgt_show = t_d.copy()
            tgt_show[w_d == 0] = NO_TARGET
            g = cv2.cvtColor(disp((gate[i, 0].clamp(0, 1) * 255).round().byte().cpu().numpy()), cv2.COLOR_GRAY2RGB)
            err = error_map(p_d, t_d, w_d)         # the metric's view: the full prediction on the target cells
            if road is not None:                   # colour on the predicted paved road only
                off = disp((road[i, 0].clamp(0, 1) * 255).round().byte().cpu().numpy()) < 128
                p_d, g = p_d.copy(), g.copy()
                p_d[off] = NO_TARGET
                g[off] = NO_TARGET
            out_frames.append({
                "t": int(b["t"][i]),
                "real": disp(to_u8(naive[i])), "model": p_d, "target": tgt_show,
                "error": err, "gate": g,
                "L1": {k: acc[k]["all"]["L1"] for k in acc},
                "L1_occ": {k: acc[k]["occluded"]["L1"] for k in acc},
            })
    return out_frames


def plot(w: int, h: int, series: dict, n: int, cur: int, title: str) -> np.ndarray:
    """Line chart of per-frame errors for model and real map (one y axis), time cursor at frame index cur."""
    p = np.full((h, w, 3), BG, np.uint8)
    x0, x1, y0, y1 = 58, w - 150, 40, h - 34
    vals = [v for s in series.values() for v in s if v is not None]
    top = max(10.0, float(np.ceil(max(vals) * 1.1 / 10) * 10)) if vals else 10.0
    for k in range(5):
        v = top * k / 4
        y = int(y1 - v / top * (y1 - y0))
        cv2.line(p, (x0, y), (x1, y), GRID, 1)
        text(p, f"{v:.0f}", (14, y + 5), 0.42, INK2)
    for s in (0, 5, 10, 15, 20):
        x = int(x0 + min(s * 10, n - 1) / max(n - 1, 1) * (x1 - x0))
        text(p, f"{s} s", (x - 10, h - 12), 0.42, INK2)
    text(p, title, (x0, 24), 0.55)
    for k in ("real", "model"):
        col, pts, seg = SERIES[k], [], []
        for i, v in enumerate(series[k]):
            if v is None:
                if len(seg) > 1:
                    pts.append(seg)
                seg = []
                continue
            seg.append((int(x0 + i / max(n - 1, 1) * (x1 - x0)), int(y1 - min(v, top) / top * (y1 - y0))))
        if len(seg) > 1:
            pts.append(seg)
        for s in pts:
            cv2.polylines(p, [np.array(s, np.int32)], False, col, 2, cv2.LINE_AA)
        vv = [v for v in series[k] if v is not None]
        if vv:                                       # direct label at the right end: name and clip mean
            last = next(v for v in reversed(series[k]) if v is not None)
            y = int(y1 - min(last, top) / top * (y1 - y0))
            y = min(max(y - 10 if k == "real" else y + 18, y0 + 12), y1 - 12)
            cv2.line(p, (x1 + 6, y - 5), (x1 + 22, y - 5), col, 3)
            text(p, f"{'real map' if k == 'real' else 'colour model'}", (x1 + 28, y), 0.42)
            text(p, f"mean {np.mean(vv):.1f}", (x1 + 28, y + 16), 0.42, INK2)
    xc = int(x0 + cur / max(n - 1, 1) * (x1 - x0))
    cv2.line(p, (xc, y0), (xc, y1), INK, 1)
    return p


def legend(w: int, h: int) -> np.ndarray:
    p = np.full((h, w, 3), BG, np.uint8)
    text(p, "Model error vs target", (10, 30), 0.52)
    bx, by, bh = 14, 46, 220
    for y in range(bh):                               # vertical ramp, large error on top
        p[by + y, bx:bx + 24] = RAMP[int((1 - y / (bh - 1)) * 255)]
    for v in (0, 16, 32, 48, 64):
        y = int(by + (1 - v / ERR_MAX) * (bh - 1))
        cv2.line(p, (bx + 24, y), (bx + 30, y), INK2, 1)
        text(p, f"{v}{'+' if v == 64 else ''} grey levels", (bx + 36, y + 5), 0.42, INK2)
    p[by + bh + 18:by + bh + 34, bx:bx + 24] = NO_TARGET
    text(p, "not road / no target", (bx + 36, by + bh + 31), 0.42, INK2)
    lines = ["Model trust map:", "white = camera pixel kept,", "black = filled in by the model", "",
             "Maps: 100 m ahead x 60 m wide,", "forward up, car at bottom centre.", "",
             "Target: paved-road colour of each", "cell from the whole clip: cars and",
             "shadows removed, lighting evened out."]
    for k, s in enumerate(lines):
        text(p, s, (10, by + bh + 70 + 20 * k), 0.42, INK if s.endswith(":") else INK2)
    return p


def write_zoom(wr, F: list[dict], J, info, L1: dict, n: int, post: str):
    """Zoom layout: camera and error chart on the left, three large bird's-eye panels on the right (real map, colour
    model, target), 48 m ahead x 20 m wide, every 0.1 m cell drawn as 2 x 2 px, so 0.15 m lane lines are visible."""
    gap, top = 12, 64
    x0 = W_OUT - 3 * ZPW - 2 * gap - 12
    cw = x0 - 24
    ch = int(cw * 9 / 16)
    names = [("real", "Real map (baseline)"), ("model", "Colour model" + ("" if post in ("", "none") else f" + {post}")),
             ("target", "Target (whole clip)")]
    notes = ["Bird's-eye maps: 48 m ahead x 20 m wide,", "forward up, car at the bottom centre,",
             "0.05 m per pixel (one 0.1 m cell = 2 x 2 px).", "",
             "Real map: the current frame on the ground.", "Colour model: road colour, de-occluded.",
             "Target: road colour of each cell from the", "whole clip (cars removed, lighting evened",
             "out); grey = no target there."]
    for i, f in enumerate(F):
        fr = np.full((H_OUT, W_OUT, 3), BG, np.uint8)
        text(fr, f"{info.clip_id[:8]}  rig {info.rig}  t = {f['t'] / 10:5.1f} s", (12, 30), 0.6)
        fr[top:top + ch, 12:12 + cw] = cv2.resize(J.decode(f["t"]), (cw, ch), interpolation=cv2.INTER_AREA)
        ph = 250
        fr[top + ch + 16:top + ch + 16 + ph, 12:12 + cw] = plot(cw, ph, L1, n, i, "Colour error (L1, grey levels)")
        for k, s in enumerate(notes):
            text(fr, s, (16, top + ch + ph + 50 + 22 * k), 0.47, INK2)
        for k, (key, title) in enumerate(names):
            x = x0 + k * (ZPW + gap)
            fr[top:top + ZPH, x:x + ZPW] = f[key]
            cv2.rectangle(fr, (x, top), (x + ZPW - 1, top + ZPH - 1), (60, 60, 60), 1)
            cv2.drawMarker(fr, (x + ZPW // 2, top + ZPH - 2), (255, 255, 255), cv2.MARKER_TRIANGLE_UP, 14, 2)
            for m in (10, 20, 30, 40):                     # range ticks every 10 m
                y = top + ZPH - int(m * 10 * ZS)
                cv2.line(fr, (x - 6, y), (x, y), INK2, 1)
                if k == 0:
                    text(fr, f"{m}", (x - 30, y + 5), 0.42, INK2)
            text(fr, title, (x, top - 14), 0.55)
            if key in ("real", "model") and f["L1"][key] is not None:
                cv2.line(fr, (x + ZPW - 96, top - 19), (x + ZPW - 80, top - 19), SERIES[key], 3)
                text(fr, f"L1 {f['L1'][key]:.1f}", (x + ZPW - 74, top - 14), 0.45, INK2)
        wr.send(np.ascontiguousarray(fr).tobytes())
        if i % 50 == 0:
            print(f"frame {i}/{n}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--ckpt", default="runs/color_v2/ckpt_best.pt")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--out", default="")
    ap.add_argument("--post", default="none", help="inference-time rule (tanitmap.models.color.post_rgb)")
    ap.add_argument("--layout", default="full", choices=("full", "zoom"),
                    help="full: 5 panels, 100 m x 60 m at 0.2 m/px; zoom: 3 panels, 48 m x 20 m at 0.05 m/px")
    ap.add_argument("--objmask", action="store_true", help="mask objects (obstacle-track boxes) out of the colour "
                                                           "observation (scripts/data/build_objmask.py)")
    a = ap.parse_args()
    sha, dev = a.clip, "cuda"
    rec = next((r for r in available("eval") if r.sha12 == sha), None)
    if rec is None or not has_colormap(sha):
        raise SystemExit(f"clip {sha}: not an eval clip with a colour target")
    model = load_checkpoint(str(paths.ROOT / a.ckpt), dev)[0]
    assert getattr(model.cfg, "color", False), "not a colour checkpoint"
    model.eval()
    name = Path(a.ckpt).parent.name
    zoom = a.layout == "zoom"
    F = run_clip(model, rec, dev, a.batch, a.post, zoom, a.objmask)
    if a.max_frames:
        F = F[:a.max_frames]
    n = len(F)
    L1 = {k: [f["L1"][k] for f in F] for k in ("model", "real")}
    L1o = {k: [f["L1_occ"][k] for f in F] for k in ("model", "real")}

    tag = name + ("" if a.post in ("", "none") else f"__{a.post}") + ("__objmask" if a.objmask else "") +         ("__zoom" if zoom else "")
    out = Path(a.out) if a.out else paths.MEDIA / "videos" / f"{sha}__color__{tag}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    import imageio_ffmpeg

    wr = imageio_ffmpeg.write_frames(str(out), (W_OUT, H_OUT), fps=a.fps, codec="libx264", pix_fmt_out="yuv420p",
                                     macro_block_size=1,
                                     output_params=["-crf", "19", "-preset", "medium", "-movflags", "+faststart"])
    wr.send(None)
    J, info = D.jpk(sha), D.rec(sha)
    if zoom:
        write_zoom(wr, F, J, info, L1, n, a.post)
        wr.close()
        print("wrote", out, flush=True)
        return
    leg = legend(W_OUT - 1560, H_OUT - 540)
    names = [("real", "Real map (baseline)"), ("model", "Colour model"), ("target", "Target (whole clip)"),
             ("error", "Model error"), ("gate", "Model trust map")]
    for i, f in enumerate(F):
        fr = np.full((H_OUT, W_OUT, 3), BG, np.uint8)
        fr[0:540, 0:960] = cv2.resize(J.decode(f["t"]), (960, 540), interpolation=cv2.INTER_AREA)
        text(fr, f"{info.clip_id[:8]}  rig {info.rig}  t = {f['t'] / 10:5.1f} s   front camera -> road colour map",
             (14, 28), 0.6)
        fr[0:270, 960:1920] = plot(960, 270, L1, n, i, "Colour error on all target cells (L1, grey levels)")
        fr[270:540, 960:1920] = plot(960, 270, L1o, n, i,
                                     "Colour error where something covers the road now (occluded cells)")
        for k, (key, title) in enumerate(names):
            x = 10 + k * 310
            fr[576:576 + PH, x:x + PW] = f[key]
            cv2.rectangle(fr, (x, 576), (x + PW - 1, 576 + PH - 1), (60, 60, 60), 1)
            cv2.drawMarker(fr, (x + PW // 2, 576 + PH - 1), (255, 255, 255), cv2.MARKER_TRIANGLE_UP, 12, 2)
            text(fr, title, (x, 560), 0.52)
            if key in ("real", "model") and f["L1"][key] is not None:     # swatch carries identity, text stays ink
                cv2.line(fr, (x + PW - 92, 555), (x + PW - 76, 555), SERIES[key], 3)
                text(fr, f"L1 {f['L1'][key]:.1f}", (x + PW - 70, 560), 0.45, INK2)
        fr[540:1080, 1560:1920] = leg
        wr.send(np.ascontiguousarray(fr).tobytes())
        if i % 50 == 0:
            print(f"frame {i}/{n}", flush=True)
    wr.close()
    mm = [v for v in L1["model"] if v is not None]
    rr = [v for v in L1["real"] if v is not None]
    print(f"clip {sha}: mean L1 model {np.mean(mm):.1f} vs real map {np.mean(rr):.1f} over {n} frames", flush=True)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
