#!/usr/bin/env python
"""Evidence video of a wide + tele model: complete evaluation clips, its map next to a second map.

  python scripts/viz/tele_video.py --ckpt runs/blend_v2/ckpt_best.pt --compare runs/blend_v1/ckpt_best.pt \
                                   --color runs/color_v5/ckpt_best.pt --refs core/m2_v5,core/m1_v3_tele
  python scripts/viz/tele_video.py --ckpt runs/m2_v5/ckpt_best.pt       # the same model with and without the tele camera

The second map (--compare) is either "wide_only", the same network without its tele camera (the suite's "drop_second"
variant), or another checkpoint.  Single-frame models, memory models and combined maps all work; with a memory the road
behind the car is shown as well.  The clips are those of an earlier evidence video (its .json), so the videos can be
compared clip by clip and nothing is picked for looking good.  Maps are computed as in the core suite; the scores are
compared with the saved core results and the agreement is printed.

Layout (1920 x 1080, 10 frames per second = real time)
  left    tele camera and wide camera, both with the first map painted on the ground | score of every frame and scores
          by distance of both maps
  right   bird's-eye views, forward up, 100 m ahead and 20 m behind the car, 8 pixels per metre:
          labels | first map | second map | our road colour (with --color)
Interrupted runs continue where they stopped.  Writes media/videos/evidence__<name>.mp4 (git-ignored: derived from
licensed data).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]
from evidence_video import (AHEAD, ALPHA, BACK, BG, FPS, H_OUT, INK, INK2, LABEL, LINE, LUT, PX, W_OUT, bev,  # noqa: E402
                            card, own_car, run_color, run_maps as run_memory, text, writer)
from tanitmap import paths  # noqa: E402
from tanitmap.data import calib, corpus, objmask  # noqa: E402
from tanitmap.data.batch import prepare_eval_rig  # noqa: E402
from tanitmap.data.datasets import FrameDataset, available, pack_args  # noqa: E402
from tanitmap.data.jpk import JpkReader  # noqa: E402
from tanitmap.eval.metrics import MAP_CLASSES, SegAccumulator, upsample_to_fine  # noqa: E402
from tanitmap.eval.runner import EVAL_ROOT, load_checkpoint  # noqa: E402
from tanitmap.eval.suites import SUITES  # noqa: E402
from tanitmap.geometry.bev import CLASS_COLORS, CLASS_NAMES, NOT_SEEN  # noqa: E402
from tanitmap.geometry.project import project, unproject  # noqa: E402
from tanitmap.models.mapper import crop_gt  # noqa: E402
from tanitmap.server import data_api as D  # noqa: E402

COL = {"a": (63, 151, 224), "b": (217, 130, 43)}            # first and second map: the two lines of the chart
PH = (AHEAD + BACK) * PX                       # 960
X_BEV, Y_BEV, W_BEV = 924, 64, 984             # the bird's-eye panels share this width
TELE = (12, 64, 900, 315)                      # x, y, w, h
WIDE = (12, 391, 640, 360)
SIDEBAR = (668, 391, 244, 360)
CHART = (12, 766, 440, 306)
TABLE = (468, 766, 444, 306)
BANDS = ("0-20m", "20-40m", "40-60m", "60-100m")
BOTH = ("a", "b")
WORDS = {                                      # how the two maps are called: panels, chart, table, head line, summary
    "wide_only": {"panel": ("Map: wide + tele", "Map: wide only"), "line": ("Wide + tele", "Wide only"),
                  "column": ("with tele", "wide only"), "head": "score {:.2f} with tele, {:.2f} wide only",
                  "row": ("{}", "The same model without its tele camera")},
    "model": {"panel": ("New map", "Earlier map"), "line": ("New map", "Earlier map"), "column": ("new", "earlier"),
              "head": "score {:.2f} new map, {:.2f} earlier map", "row": ("{}", "{}")}}
TITLE = {"m1_v2_T": "Older single-frame model, wide", "m2_v4": "Older memory model, wide",
         "m1_v3_tele": "Single-frame model, wide + tele", "m2_v5": "Memory model, wide + tele",
         "blend_v1": "Earlier combined map, wide", "blend_v2": "New combined map, wide + tele"}
SETUP = {"m1_v3_tele": "a single-frame model trained with wide + tele, no memory of earlier frames",
         "m2_v5": "one model with a memory of earlier frames, trained with wide + tele",
         "m2_v4": "one model with a memory of earlier frames, wide camera only",
         "blend_v1": "the combined map of the first evidence video, wide camera only",
         "blend_v2": "memory model close to the car, single-frame model farther ahead, both with wide + tele"}


def src_rig(rec, camera: str, scale: float, crop_top: float = 0.0, size=None, dev="cuda") -> dict:
    c = calib.cam_arrays(rec.clip_id, camera, scale)
    c["pp"] = c["pp"] - np.array([0.0, crop_top * scale])
    if size is not None:
        c["size"] = np.array(size, float)
    return {k: (torch.as_tensor(v).to(dev).long()[None, None] if k == "kind" else
                torch.as_tensor(v, dtype=torch.float32).to(dev)[None, None]) for k, v in c.items()}


def rays(rig: dict, hw: tuple[int, int]):
    """Origin (3,) and unit directions (H, W, 3) of all pixels in the car's frame."""
    H, W = hw
    v, u = torch.meshgrid(torch.arange(H, device="cuda", dtype=torch.float32),
                          torch.arange(W, device="cuda", dtype=torch.float32), indexing="ij")
    T = rig["T"][0, 0]
    return T[:3, 3], (unproject(rig, torch.stack([u, v], -1).view(1, 1, -1, 2))[0, 0] @ T[:3, :3].T).view(H, W, 3)


def ground_grid(o: torch.Tensor, d: torch.Tensor):
    """Every pixel's ground point as a sampling position in the 0.2 m map window, and whether it lies inside."""
    s = -o[2] / d[..., 2]
    p = o + s[..., None] * d
    ok = (d[..., 2] < -1e-3) & (s > 0) & (p[..., 0] >= 0) & (p[..., 0] < 100) & (p[..., 1].abs() < 30)
    return torch.stack([p[..., 1] / 30, p[..., 0] / 50 - 1], -1)[None].float(), ok


class Views:
    """Geometry of one clip's two cameras for painting and for the outlines of the tele camera's view."""
    DEPTH = 30.0                               # m, distance at which the tele camera is matched to the wide one

    @torch.no_grad()
    def __init__(self, rec, second: str):
        camera, pack = second.rsplit(".", 1)
        self.wide, self.tele = D.jpk(rec.sha12), JpkReader(rec.frames_path(camera, pack))
        hw, ht = self.wide.header, self.tele.header
        self.hw, self.ht = (hw["height"], hw["width"]), (ht["height"], ht["width"])
        self.row = {g: j for j, g in enumerate(ht["gt_t"])}
        o, d = rays(src_rig(rec, corpus.FRONT, hw["scale"]), self.hw)
        self.ground_w, ok = ground_grid(o, d)
        self.ok_w = ok & ~torch.from_numpy(own_car(rec.sha12)).to(ok.device)
        ts = ht["width"] / 1920
        o, d = rays(src_rig(rec, camera, ts, ht["crop_top"], self.ht[::-1]), self.ht)
        self.ground_t, self.ok_t = ground_grid(o, d)
        # tele pixel -> source pixel of the wide camera: the object masks exist for the wide camera only
        full = src_rig(rec, corpus.FRONT, 1.0)
        uv = project(full, (o + self.DEPTH * d).view(1, -1, 3))[0][0, 0].view(*self.ht, 2).cpu().numpy().astype(np.float32)
        self.to_wide = uv
        s = WIDE[2] / 1920
        edge = np.concatenate([uv[0, ::40], uv[::20, -1], uv[-1, ::-40], uv[::-20, 0]])
        self.outline = np.round((edge + 0.5) * s - 0.5).astype(np.int32)
        # left and right end of the tele camera's view on the ground: direction of the first and last column at the horizon
        self.fan = []
        for c in (0, -1):
            r = d[:, c][d[:, c, 2].abs().argmin()]
            self.fan.append((float(o[0]), float(o[1]), math.atan2(float(r[1]), float(r[0]))))

    def objects(self, masks, t: int) -> tuple[np.ndarray, np.ndarray]:
        """Vehicles and people in the wide and in the tele image (bool)."""
        if masks is None:
            return np.zeros(self.hw, bool), np.zeros(self.ht, bool)
        h = self.wide.header
        w = objmask.rasterise(masks, t, self.hw, h["scale"], h.get("crop_top") or 0) > 0
        m = objmask.rasterise(masks, t, (1080, 1920), 1.0, 0)
        return w, cv2.remap(m, self.to_wide[..., 0], self.to_wide[..., 1], cv2.INTER_NEAREST) > 0


def panels(colour: bool) -> tuple[int, int]:
    """Width of a bird's-eye panel and the step to the next one."""
    return (240, 248) if colour else (320, 332)


def run_maps(models: dict, rec, V: Views, n_max: int) -> dict:
    """Both maps of every frame.  models: key -> (model, kind, with its tele camera)."""
    if models["a"][1] == "m1" and models["b"][0] is models["a"][0]:
        return run_single(models["a"][0], rec, V, n_max)
    M = {"score": {}, "sum": {}, "map02": {}}
    for k, (model, kind, second) in models.items():
        if kind != "m2":
            raise SystemExit("a comparison of two checkpoints needs memory models or combined maps")
        g = {"cam_w": (V.ground_w, V.ok_w), "cam_t": (V.ground_t, V.ok_t)} if k == "a" else {}
        o = run_memory(model, rec, SUITES["core"].get("odo_noise", 1.0), n_max, second=second, grounds=g)
        M[k], M[f"back_{k}"] = o["map"], o["back"]
        M["score"][k], M["sum"][k], M["map02"][k] = o["score"], o["sum"], o["map02"]
        if k == "a":
            M.update({n: o[n] for n in ("frames", "gt", "cam_w", "cam_t")}, back_gt=o["back_gt"], has=o["has2"])
        elif o["frames"] != M["frames"]:
            raise SystemExit(f"{rec.sha12}: the two models use different frames")
    return M


@torch.no_grad()
def run_single(model, rec, V: Views, n_max: int, dev="cuda") -> dict:
    """A single-frame model with and without its tele camera (tanitmap/eval/runner.py, variants nominal / wide_only)."""
    prep = model.cfg.extra["prep"]
    ds = FrameDataset(rec.split, recs=[rec], random_t=False, frames=list(range(n_max or rec.T)), **pack_args(prep))
    acc = {k: SegAccumulator(device=dev) for k in BOTH}
    out = {"frames": [t for _, t in ds.items], "gt": [], "map02": {k: [] for k in BOTH}, "cam_w": [], "cam_t": [], "has": [],
           **{k: [] for k in BOTH}, "score": {k: [] for k in BOTH}}
    geo = {}
    for b in DataLoader(ds, batch_size=4, num_workers=3):
        out["has"] += b["has2"].tolist()
        for k in BOTH:
            x = prepare_eval_rig(b if k == "a" else {n: v for n, v in b.items() if n not in ("img2", "has2")
                                                        and not n.startswith("cam2_")}, dev, None, prep)
            B = x["images"].shape[0]
            assert x["images"].shape[1] == (2 if k == "a" else 1), x["images"].shape
            if (k, B) not in geo:
                geo[k, B] = model.geometry(x["rig"], tuple(x["images"].shape[-2:]))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(x["images"], x["rig"], x["pix_valid"], geo[k, B])
            pr = torch.softmax(crop_gt(o["logits"]).float(), 1)
            pf, codes = upsample_to_fine(pr), x["codes"]
            acc[k].add(pf, codes)
            for i in range(B):
                one = SegAccumulator(device=dev)
                one.add(pf[i:i + 1], codes[i:i + 1])
                out["score"][k].append(one.summary()["mIoU"])
            out[k] += list(pf.argmax(1).byte().cpu().numpy())
            out["map02"][k] += list(pr.argmax(1).byte().cpu().numpy())
            if k == "a":
                out["gt"] += list(codes.byte().cpu().numpy())
                for name, g, ok in (("cam_w", V.ground_w, V.ok_w), ("cam_t", V.ground_t, V.ok_t)):
                    for i in range(B):
                        c = F.grid_sample(pr[i:i + 1], g, mode="bilinear", padding_mode="border", align_corners=False)
                        c = c[0].argmax(0)
                        c[~ok] = NOT_SEEN
                        out[name].append(c.byte().cpu().numpy())
    out["sum"] = {k: a.summary() for k, a in acc.items()}
    nothing = [np.full((300, 600), NOT_SEEN, np.uint8)] * len(out["frames"])          # no memory: nothing behind the car
    return {**out, **{f"back_{k}": nothing for k in ("gt", *BOTH)}}


# ------------------------------------------------------------------------------------------------------- drawing
def decorate(img, x: int, w: int, fan: list | None):
    """Distance ticks, the car and (fan) the two ends of the tele camera's view."""
    cx, cy = x + w // 2, Y_BEV + AHEAD * PX
    for m in (20, 40, 60, 80):
        yy = cy - m * PX
        cv2.line(img, (x, yy), (x + 8, yy), INK, 1)
        text(img, f"{m} m", x + 12, yy + 5, 12)
    if fan:
        view = img[Y_BEV:cy, x:x + w]
        for px, py, a in fan:
            p0 = (int(w // 2 - py * PX), int((AHEAD - px) * PX))
            p1 = (int(p0[0] - 200 * PX * math.sin(a)), int(p0[1] - 200 * PX * math.cos(a)))
            cv2.line(view, p0, p1, (250, 250, 250), 1, cv2.LINE_AA)
    cv2.rectangle(img, (cx - 8, cy - 29), (cx + 8, cy + 8), (12, 12, 14), -1)
    cv2.rectangle(img, (cx - 8, cy - 29), (cx + 8, cy + 8), (250, 250, 250), 2)


def chart(score: dict, words: dict) -> tuple[np.ndarray, list[int]]:
    x, y, w, h = CHART
    p = np.full((h, w, 3), BG, np.uint8)
    x0, x1, y0, y1 = 40, w - 10, 56, h - 28
    n = max(1, len(score["a"]) - 1)
    top = max(0.4, math.ceil(max(max(v) for v in score.values()) * 10) / 10)
    for v in np.arange(0, top + 1e-6, 0.2 if top > 0.5 else 0.1):
        yy = int(y1 - v / top * (y1 - y0))
        cv2.line(p, (x0, yy), (x1, yy), LINE if v == 0 else (40, 43, 50), 1)
        text(p, f"{v:.1f}", x0 - 8, yy + 5, 13, INK2, right=True)
    xs = [int(x0 + i / n * (x1 - x0)) for i in range(n + 1)]
    for s in range(0, n + 1, 50):
        text(p, f"{s // FPS} s", min(xs[s], x1 - 26), h - 8, 13, INK2)
    for k, col in (("b", COL["b"]), ("a", COL["a"])):
        pts = np.array([[a, int(y1 - v / top * (y1 - y0))] for a, v in zip(xs, score[k])], np.int32)
        cv2.polylines(p, [pts], False, col, 2, cv2.LINE_AA)
    text(p, "Score of every frame, all distances (mIoU)", 0, 18, 15)
    for s, col, xx in ((words["line"][0], COL["a"], x0), (words["line"][1], COL["b"], x0 + 130)):
        cv2.line(p, (xx, 36), (xx + 20, 36), col, 3)
        text(p, s, xx + 28, 41, 14, INK2)
    return p, xs


def table(clip: dict, ref: dict, n_all: int, words: dict) -> np.ndarray:
    x, y, w, h = TABLE
    p = np.full((h, w, 3), BG, np.uint8)
    text(p, "Scores by distance (mIoU)", 0, 18, 15)
    right = (218, 296, 374, 444)
    text(p, "this clip", right[1], 46, 14, INK2, right=True)
    text(p, f"all {n_all} clips", right[3], 46, 14, INK2, right=True)
    for k, r in enumerate(right):
        text(p, words["column"][k % 2], r, 68, 13, INK2, right=True)
    cv2.line(p, (0, 78), (w, 78), LINE, 1)

    def get(s, row):
        v = s["by_range"][row]["mIoU"] if row in BANDS else s["mIoU"] if row == "all" else s["iou"][row]
        return float("nan") if v is None else v

    has_lane = clip["a"]["gt_share"]["lane-line"] > 0
    rows = [(b.replace("-", " to ").replace("m", " m"), b) for b in BANDS] + [("All distances", "all"), ("Lane lines (IoU)", "lane-line")]
    for j, (title, key) in enumerate(rows):
        yy = 106 + 33 * j
        if key == "all":
            cv2.line(p, (0, yy - 22), (w, yy - 22), LINE, 1)
        text(p, title, 0, yy, 14, bold=key == "all")
        for k, s in enumerate((clip["a"], clip["b"], ref["a"], ref["b"])):
            v = get(s, key)
            none = math.isnan(v) or (k < 2 and key == "lane-line" and not has_lane)
            text(p, "none" if none else f"{v:.3f}", right[k], yy, 14, INK if k < 2 else INK2, bold=key == "all", right=True)
    return p


def sidebar(memory: bool) -> np.ndarray:
    x, y, w, h = SIDEBAR
    p = np.full((h, w, 3), BG, np.uint8)
    text(p, "Colours", 0, 16, 15, bold=True)
    for k, c in enumerate([c for c in range(8) if CLASS_NAMES[c] in LABEL and CLASS_NAMES[c] != "seen-no-class"]
                          + [CLASS_NAMES.index("seen-no-class")]):
        yy = 42 + 22 * k
        cv2.rectangle(p, (0, yy - 12), (16, yy + 1), tuple(int(v) for v in CLASS_COLORS[c]), -1)
        text(p, LABEL[CLASS_NAMES[c]], 26, yy, 14)
    ours = (("Our maps: made frame by frame,", "as in the car. Behind the car", "they come from memory.") if memory else
            ("Our maps: one frame at a time,", "no memory of earlier frames."))
    for k, s in enumerate(("Labels: made from the whole", "clip, so they also know road", "the cameras see only later.", "", *ours,
                           "", "Vehicles stay unpainted.")):
        text(p, s, 0, 224 + 16 * k, 13, INK2)
    return p


def paint(img: np.ndarray, lab: np.ndarray, objects: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    lab = np.where(objects, NOT_SEEN, lab)
    a = np.where(lab < 8, ALPHA[np.minimum(lab, 7)], 0.0)[..., None]
    return cv2.resize((img * (1 - a) + LUT[lab] * a).astype(np.uint8), size, interpolation=cv2.INTER_AREA)


def tag(img, s: str, x: int, y: int, w: int):
    cv2.rectangle(img, (x, y), (x + w, y + 28), BG, -1)
    text(img, s, x + 10, y + 20, 16)


def render_clip(path: Path, rec, V: Views, M: dict, C: dict | None, head: str, ref: dict, n_all: int, words: dict, memory: bool):
    masks = objmask.load(rec.sha12)
    pw, step = panels(C is not None)
    base = np.full((H_OUT, W_OUT, 3), BG, np.uint8)
    text(base, head, 12, 40, 22, bold=True)
    c, xs = chart(M["score"], words)
    for (x, y, w, h), p in ((CHART, c), (TABLE, table(M["sum"], ref, n_all, words)), (SIDEBAR, sidebar(memory))):
        base[y:y + h, x:x + w] = p
    for k, s in enumerate(("Labels", *words["panel"], "Our road colour")[:3 + (C is not None)]):
        text(base, s, X_BEV + k * step, 50, 20, bold=True)
    text(base, f"Bird's-eye views: 100 m ahead, 20 m behind the car, {pw // PX} m wide. Dark = no data.", X_BEV, Y_BEV + PH + 22, 15, INK2)
    text(base, "Thin white lines: the tele camera sees the road between them.", X_BEV, Y_BEV + PH + 43, 15, INK2)
    wr = writer(path)
    for i, t in enumerate(M["frames"]):
        fr = base.copy()
        ow, ot = V.objects(masks, t)
        x, y, w, h = TELE
        fr[y:y + h, x:x + w] = paint(V.tele.decode(V.row[t]), M["cam_t"][i], ot, (w, h))
        tag(fr, "Tele camera with our map" if M["has"][i] else "Tele camera (not used: too far off in time)", x, y,
            236 if M["has"][i] else 390)
        x, y, w, h = WIDE
        im = paint(V.wide.decode(t), M["cam_w"][i], ow, (w, h))
        cv2.polylines(im, [V.outline], True, (250, 250, 250), 1, cv2.LINE_AA)
        fr[y:y + h, x:x + w] = im
        tag(fr, "Wide camera with our map. Box: view of the tele camera", x, y, 462)
        x, y, w, h = CHART
        cv2.line(fr, (x + xs[i], y + 56), (x + xs[i], y + h - 28), INK, 1)
        views = [bev(LUT[M[k][i]], LUT[M[f"back_{k}"][i]]) for k in ("gt", "a", "b")] + ([C[t]] if C is not None else [])
        for k, p in enumerate(views):
            x, off = X_BEV + k * step, (p.shape[1] - pw) // 2
            fr[Y_BEV:Y_BEV + PH, x:x + pw] = p[:, off:off + pw]
            decorate(fr, x, pw, V.fan if k == 1 else None)
        if C is not None:
            for k, s in enumerate(("Road without vehicles,", "only ahead of the car:", "no memory yet.")):
                text(fr, s, X_BEV + 3 * step + 14, Y_BEV + AHEAD * PX + 60 + 22 * k, 15, INK2)
        text(fr, f"{t / FPS:4.1f} s", 912, 40, 20, INK2, right=True)
        wr.send(fr.tobytes())
    wr.close()


def results(name: str, variant: str) -> dict:
    """Saved core result of one variant: its scores and the score of every clip."""
    r = json.loads((EVAL_ROOT / name / "results.json").read_text())["variants"][variant]
    mode = "m2" if "m2" in r["modes"] else "m1"
    return {"sum": r["modes"][mode], "mode": mode, "clips": {c["sha12"]: c[mode]["mIoU"] for c in r["per_clip"]}}


def same_cells(saved: Path, mode: str, M: dict, k: str) -> float | None:
    """Share of the cells in which a map equals the one saved by the suite."""
    if not saved.exists():
        return None
    z = np.load(saved)
    row, cls = {int(t): i for i, t in enumerate(z["frames"])}, z[f"{mode}_cls"]
    return float(np.mean([(cls[row[t]] == m).mean() for t, m in zip(M["frames"], M["map02"][k]) if t in row]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="a wide + tele model")
    ap.add_argument("--compare", default="wide_only", help="wide_only (the same model without its tele camera) or a checkpoint")
    ap.add_argument("--color", default="", help="colour checkpoint: adds a panel with the road colour")
    ap.add_argument("--refs", default="", help="results shown beside them on the last card, e.g. core/m1_v2_T,core/blend_v1")
    ap.add_argument("--clips-of", default="evidence__blend_v1", help="take the clips of this earlier video")
    ap.add_argument("--clips", default="", help="comma-separated sha12 instead")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    name, other = Path(a.ckpt).parent.name, "" if a.compare == "wide_only" else Path(a.compare).parent.name
    words, videos = WORDS["model" if other else "wide_only"], paths.MEDIA / "videos"
    saved = {"a": f"core/{name}", "b": f"core/{other or name}"}
    res = {"a": results(saved["a"], "nominal"), "b": results(saved["b"], "nominal" if other else "wide_only")}
    ref, per = {k: r["sum"] for k, r in res.items()}, {k: r["clips"] for k, r in res.items()}
    n_all = len(per["a"])
    ids = (a.clips.split(",") if a.clips else
           [c["sha12"] for c in json.loads((videos / f"{a.clips_of}.json").read_text())["clips"]])
    out = Path(a.out) if a.out else videos / f"evidence__{name}.mp4"
    tmp = paths.ROOT / "cache" / f"segments_{out.stem}"
    tmp.mkdir(parents=True, exist_ok=True)
    recs = {r.sha12: r for s in ("eval", "train") for r in available(s) if r.sha12 in ids}
    model, kind = load_checkpoint(str(paths.ROOT / a.ckpt))
    second = (model.m1 if kind == "m2" else model).cfg.extra["prep"]["second"]
    models = {"a": (model, kind, True),
              "b": (*load_checkpoint(str(paths.ROOT / a.compare)), True) if other else (model, kind, False)}
    colour = load_checkpoint(str(paths.ROOT / a.color))[0] if a.color else None
    memory = kind == "m2"

    segs = [tmp / "000_intro.mp4"]
    card(segs[0], "Road maps from two front cameras: wide + tele", [
        f"{len(ids)} complete clips, each about 20 seconds, in real time.", "",
        "# How the clips were chosen",
        "These clips were chosen by hand." if a.clips else
        "The same clips as in the first evidence video, in the same order: from its best to its worst score.",
        "None of the evaluation clips was used for training.", "",
        "# What you see",
        f"Left: the tele and the wide camera with {'the new' if other else 'our'} map painted on the road, and the scores.",
        "Right: the labels, " + ("the new map, the earlier map" if other else "our map from both cameras, our map from the wide camera only")
        + (", and our road colour." if colour else "."),
        "" if other else "Both maps come from the same network. For \"wide only\" its tele camera is switched off.",
        "# Setup",
        f"{'New map' if other else 'Model'}: {SETUP.get(name, name)} ({name}).",
        f"Earlier map: {SETUP.get(other, other)} ({other})." if other else "",
        "The maps are made as in our tests, including errors in the car's motion data." if memory else ""], 10)
    index, t0 = [], 10.0
    for k, sha in enumerate(ids):
        seg = tmp / f"{k + 1:03d}_{sha}.mp4"
        segs.append(seg)
        meta = seg.with_suffix(".json")
        if not meta.exists():
            rec = recs[sha]
            V = Views(rec, second)
            M = run_maps(models, rec, V, a.max_frames)
            s = {n: M["sum"][n]["mIoU"] for n in BOTH}
            same = {n: same_cells(EVAL_ROOT / saved[n] / "preds" / f"{sha}.npz", res[n]["mode"], M, n)
                    for n in (BOTH if other else "a")}
            head = f"Clip {k + 1} of {len(ids)}: " + words["head"].format(s["a"], s["b"])
            render_clip(seg, rec, V, M, run_color(colour, rec, a.max_frames) if colour else None, head, ref, n_all, words, memory)
            meta.write_text(json.dumps({"sha12": sha, "mIoU": s["a"], "mIoU_second": s["b"], "frames": len(M["frames"]),
                                        "no_tele": M["has"].count(False), "suite_mIoU": per["a"].get(sha),
                                        "suite_mIoU_second": per["b"].get(sha), "same_as_suite": same}))
            del M
        m = json.loads(meta.read_text())
        index.append({**m, "start_s": t0})
        print(f"{k + 1}/{len(ids)} {sha} starts {int(t0 // 60)}:{t0 % 60:04.1f}  mIoU {m['mIoU']:.4f} (suite {m['suite_mIoU']})  "
              f"second map {m['mIoU_second']:.4f} (suite {m['suite_mIoU_second']})  same cells {m['same_as_suite']}  "
              f"frames without tele {m['no_tele']}", flush=True)
        t0 += m["frames"] / FPS

    def row(title, s):
        return [title, f"{s['mIoU']:.3f}"] + [f"{s['by_range'][b]['mIoU']:.3f}" for b in ("0-20m", "40-60m", "60-100m")]
    titles = [t.format(TITLE.get(n, n)) for t, n in zip(words["row"], (name, other))]
    rows = [["", "All distances", "0 to 20 m", "40 to 60 m", "60 to 100 m"], row(titles[0], ref["a"]), row(titles[1], ref["b"])]
    for r in [r for r in a.refs.split(",") if r]:
        rows.append(row(TITLE.get(Path(r).name, Path(r).name), results(r, "nominal")["sum"]))
    two = ("new map", "earlier map") if other else ("with the tele camera", "without it")
    better = sum(per["a"][c] > per["b"][c] for c in per["a"])
    lines = ["Scores are mean IoU over the 7 classes: 1 is a perfect match with the labels.", "",
             "# Compared" if other else "# What the tele camera does",
             f"{'The new map' if other else 'The map with the tele camera'} scores higher on {better} of {n_all} clips.",
             f"Lane lines: {two[0]} {ref['a']['iou']['lane-line']:.3f}, {two[1]} {ref['b']['iou']['lane-line']:.3f}."]
    if "behind" in ref["a"] and "behind" in ref["b"]:
        lines.append(f"Road behind the car: {two[0]} {ref['a']['behind']['mIoU']:.3f}, {two[1]} {ref['b']['behind']['mIoU']:.3f}.")
    weak = sorted((v, c) for c, v in ref["a"]["iou"].items() if CLASS_NAMES.index(c) in MAP_CLASSES)[:3]
    lines += ["", "# Where it is still weak", ", ".join(f"{LABEL[c]} {v:.2f}" for v, c in weak) + ", and everything far ahead."]
    segs.append(tmp / "999_summary.mp4")
    card(segs[-1], f"Results on all {n_all} evaluation clips", lines, 10, rows)
    lst = tmp / "list.txt"
    lst.write_text("".join(f"file '{s}'\n" for s in segs))
    part = out.with_suffix(".part.mp4")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", "-movflags", "+faststart", str(part)], check=True)
    part.replace(out)
    out.with_suffix(".json").write_text(json.dumps({"ckpt": a.ckpt, "compare": a.compare, "color": a.color, "clips": index}, indent=1))
    for f in segs + [s.with_suffix(".json") for s in segs[1:-1]] + [lst]:
        f.unlink()
    tmp.rmdir()
    print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB)", flush=True)


if __name__ == "__main__":
    main()
