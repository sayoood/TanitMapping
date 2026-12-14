#!/usr/bin/env python
"""Evidence video of a wide + tele model: complete evaluation clips, its map with and without the tele camera.

  python scripts/viz/tele_video.py [--ckpt runs/m1_v3_tele/ckpt_best.pt] [--results core/m1_v3_tele]
                                   [--refs core/m1_v2_T,core/blend_v1] [--clips-of evidence__blend_v1 | --clips sha12,..]
                                   [--max-frames 0] [--out ...]

The clips are those of an earlier evidence video (its .json), so the two videos can be compared clip by clip and nothing
is picked for looking good with the tele camera.  Both maps come from the same network and the same wide frames; "wide
only" leaves the tele camera out of its input (the suite's "drop_second" variant).  The scores are compared with the
saved core results and the agreement is printed.

Layout (1920 x 1080, 10 frames per second = real time)
  left    tele camera and wide camera, both with the wide + tele map painted on the ground | score of every frame and
          scores by distance, with and without the tele camera
  right   bird's-eye views, forward up, 100 m ahead of the car, 34 m wide, 9 pixels per metre:
          labels | wide + tele | wide only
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
from evidence_video import (ALPHA, BG, FPS, H_OUT, INK, INK2, LABEL, LINE, LUT, W_OUT, card, own_car,  # noqa: E402
                            text, writer)
from tanitmap import paths  # noqa: E402
from tanitmap.data import calib, corpus, objmask  # noqa: E402
from tanitmap.data.batch import prepare_eval_rig  # noqa: E402
from tanitmap.data.datasets import FrameDataset, available, pack_args  # noqa: E402
from tanitmap.data.jpk import JpkReader  # noqa: E402
from tanitmap.eval.metrics import SegAccumulator, upsample_to_fine  # noqa: E402
from tanitmap.eval.runner import EVAL_ROOT, load_checkpoint  # noqa: E402
from tanitmap.geometry.bev import CLASS_COLORS, CLASS_NAMES, NOT_SEEN  # noqa: E402
from tanitmap.geometry.project import project, unproject  # noqa: E402
from tanitmap.models.mapper import crop_gt  # noqa: E402
from tanitmap.server import data_api as D  # noqa: E402

COL = {"tele": (63, 151, 224), "wide": (217, 130, 43)}      # wide + tele, wide only: the two lines of the chart
PX, AHEAD, BACK, SIDE = 9, 100, 4, 17          # bird's-eye pixels per metre; metres ahead, behind, to each side
PW, PH = 2 * SIDE * PX, (AHEAD + BACK) * PX    # 306 x 936
X_BEV, Y_BEV = 936, 64
TELE = (12, 64, 900, 315)                      # x, y, w, h
WIDE = (12, 391, 640, 360)
SIDEBAR = (668, 391, 244, 360)
CHART = (12, 766, 440, 306)
TABLE = (468, 766, 444, 306)
BANDS = ("0-20m", "20-40m", "40-60m", "60-100m")
BOTH = ("tele", "wide")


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


@torch.no_grad()
def run_maps(model, rec, V: Views, n_max: int, dev="cuda") -> dict:
    """Both maps of every frame, computed as in the core suite (tanitmap/eval/runner.py, variants nominal / wide_only)."""
    prep = model.cfg.extra["prep"]
    ds = FrameDataset(rec.split, recs=[rec], random_t=False, frames=list(range(n_max or rec.T)), **pack_args(prep))
    acc = {k: SegAccumulator(device=dev) for k in BOTH}
    out = {"frames": [t for _, t in ds.items], "gt": [], "map02": [], "cam_w": [], "cam_t": [], "has": [],
           **{k: [] for k in BOTH}, "score": {k: [] for k in BOTH}}
    geo = {}
    for b in DataLoader(ds, batch_size=4, num_workers=3):
        out["has"] += b["has2"].tolist()
        for k in BOTH:
            x = prepare_eval_rig(b if k == "tele" else {n: v for n, v in b.items() if n not in ("img2", "has2")
                                                        and not n.startswith("cam2_")}, dev, None, prep)
            B = x["images"].shape[0]
            assert x["images"].shape[1] == (2 if k == "tele" else 1), x["images"].shape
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
            if k == "tele":
                out["gt"] += list(codes.byte().cpu().numpy())
                out["map02"] += list(pr.argmax(1).byte().cpu().numpy())
                for name, g, ok in (("cam_w", V.ground_w, V.ok_w), ("cam_t", V.ground_t, V.ok_t)):
                    for i in range(B):
                        c = F.grid_sample(pr[i:i + 1], g, mode="bilinear", padding_mode="border", align_corners=False)
                        c = c[0].argmax(0)
                        c[~ok] = NOT_SEEN
                        out[name].append(c.byte().cpu().numpy())
    out["sum"] = {k: a.summary() for k, a in acc.items()}
    return out


# ------------------------------------------------------------------------------------------------------- drawing
def bev(codes: np.ndarray) -> np.ndarray:
    """Class raster at 0.1 m, (1000, 600) -> (PH, PW) panel, forward up; the strip behind the car stays empty."""
    c = LUT[codes[:10 * AHEAD, 300 - 10 * SIDE:300 + 10 * SIDE]]
    c = np.concatenate([np.broadcast_to(LUT[NOT_SEEN], (10 * BACK, *c.shape[1:])), c])
    return cv2.resize(np.ascontiguousarray(c[::-1, ::-1]), (PW, PH), interpolation=cv2.INTER_AREA)


def decorate(img, x: int, fan: list | None):
    """Distance ticks, the car and (fan) the two ends of the tele camera's view."""
    cx, cy = x + PW // 2, Y_BEV + AHEAD * PX
    for m in (20, 40, 60, 80):
        yy = cy - m * PX
        cv2.line(img, (x, yy), (x + 8, yy), INK, 1)
        text(img, f"{m} m", x + 12, yy + 5, 12)
    if fan:
        view = img[Y_BEV:Y_BEV + PH, x:x + PW]
        for px, py, a in fan:
            p0 = (int(PW // 2 - py * PX), int((AHEAD - px) * PX))
            p1 = (int(p0[0] - 200 * PX * math.sin(a)), int(p0[1] - 200 * PX * math.cos(a)))
            cv2.line(view, p0, p1, (250, 250, 250), 1, cv2.LINE_AA)
    cv2.rectangle(img, (cx - 9, cy - 33), (cx + 9, cy + 9), (12, 12, 14), -1)
    cv2.rectangle(img, (cx - 9, cy - 33), (cx + 9, cy + 9), (250, 250, 250), 2)


def chart(score: dict) -> tuple[np.ndarray, list[int]]:
    x, y, w, h = CHART
    p = np.full((h, w, 3), BG, np.uint8)
    x0, x1, y0, y1 = 40, w - 10, 56, h - 28
    n = max(1, len(score["tele"]) - 1)
    top = max(0.4, math.ceil(max(max(v) for v in score.values()) * 10) / 10)
    for v in np.arange(0, top + 1e-6, 0.2 if top > 0.5 else 0.1):
        yy = int(y1 - v / top * (y1 - y0))
        cv2.line(p, (x0, yy), (x1, yy), LINE if v == 0 else (40, 43, 50), 1)
        text(p, f"{v:.1f}", x0 - 8, yy + 5, 13, INK2, right=True)
    xs = [int(x0 + i / n * (x1 - x0)) for i in range(n + 1)]
    for s in range(0, n + 1, 50):
        text(p, f"{s // FPS} s", min(xs[s], x1 - 26), h - 8, 13, INK2)
    for k, col in (("wide", COL["wide"]), ("tele", COL["tele"])):
        pts = np.array([[a, int(y1 - v / top * (y1 - y0))] for a, v in zip(xs, score[k])], np.int32)
        cv2.polylines(p, [pts], False, col, 2, cv2.LINE_AA)
    text(p, "Score of every frame, all distances (mIoU)", 0, 18, 15)
    for s, col, xx in (("Wide + tele", COL["tele"], x0), ("Wide only", COL["wide"], x0 + 130)):
        cv2.line(p, (xx, 36), (xx + 20, 36), col, 3)
        text(p, s, xx + 28, 41, 14, INK2)
    return p, xs


def table(clip: dict, ref: dict, n_all: int) -> np.ndarray:
    x, y, w, h = TABLE
    p = np.full((h, w, 3), BG, np.uint8)
    text(p, "Scores by distance (mIoU)", 0, 18, 15)
    right = (218, 296, 374, 444)
    text(p, "this clip", right[1], 46, 14, INK2, right=True)
    text(p, f"all {n_all} clips", right[3], 46, 14, INK2, right=True)
    for k, r in enumerate(right):
        text(p, ("with tele", "wide only")[k % 2], r, 68, 13, INK2, right=True)
    cv2.line(p, (0, 78), (w, 78), LINE, 1)

    def get(s, row):
        v = s["by_range"][row]["mIoU"] if row in BANDS else s["mIoU"] if row == "all" else s["iou"][row]
        return float("nan") if v is None else v

    has_lane = clip["tele"]["gt_share"]["lane-line"] > 0
    rows = [(b.replace("-", " to ").replace("m", " m"), b) for b in BANDS] + [("All distances", "all"), ("Lane lines (IoU)", "lane-line")]
    for j, (title, key) in enumerate(rows):
        yy = 106 + 33 * j
        if key == "all":
            cv2.line(p, (0, yy - 22), (w, yy - 22), LINE, 1)
        text(p, title, 0, yy, 14, bold=key == "all")
        for k, s in enumerate((clip["tele"], clip["wide"], ref["tele"], ref["wide"])):
            v = get(s, key)
            none = math.isnan(v) or (k < 2 and key == "lane-line" and not has_lane)
            text(p, "none" if none else f"{v:.3f}", right[k], yy, 14, INK if k < 2 else INK2, bold=key == "all", right=True)
    return p


def sidebar() -> np.ndarray:
    x, y, w, h = SIDEBAR
    p = np.full((h, w, 3), BG, np.uint8)
    text(p, "Colours", 0, 16, 15, bold=True)
    for k, c in enumerate([c for c in range(8) if CLASS_NAMES[c] in LABEL and CLASS_NAMES[c] != "seen-no-class"]
                          + [CLASS_NAMES.index("seen-no-class")]):
        yy = 42 + 22 * k
        cv2.rectangle(p, (0, yy - 12), (16, yy + 1), tuple(int(v) for v in CLASS_COLORS[c]), -1)
        text(p, LABEL[CLASS_NAMES[c]], 26, yy, 14)
    for k, s in enumerate(("Labels: made from the whole", "clip, so they also know road", "the cameras see only later.", "",
                           "Our maps: one frame at a time,", "no memory of earlier frames.", "", "Vehicles stay unpainted.")):
        text(p, s, 0, 228 + 17 * k, 13, INK2)
    return p


def paint(img: np.ndarray, lab: np.ndarray, objects: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    lab = np.where(objects, NOT_SEEN, lab)
    a = np.where(lab < 8, ALPHA[np.minimum(lab, 7)], 0.0)[..., None]
    return cv2.resize((img * (1 - a) + LUT[lab] * a).astype(np.uint8), size, interpolation=cv2.INTER_AREA)


def tag(img, s: str, x: int, y: int, w: int):
    cv2.rectangle(img, (x, y), (x + w, y + 28), BG, -1)
    text(img, s, x + 10, y + 20, 16)


def render_clip(path: Path, rec, V: Views, M: dict, head: str, ref: dict, n_all: int):
    masks = objmask.load(rec.sha12)
    base = np.full((H_OUT, W_OUT, 3), BG, np.uint8)
    text(base, head, 12, 40, 22, bold=True)
    c, xs = chart(M["score"])
    for (x, y, w, h), p in ((CHART, c), (TABLE, table(M["sum"], ref, n_all)), (SIDEBAR, sidebar())):
        base[y:y + h, x:x + w] = p
    for k, s in enumerate(("Labels", "Map: wide + tele", "Map: wide only")):
        text(base, s, X_BEV + k * (PW + 12), 50, 20, bold=True)
    text(base, "Bird's-eye views: 100 m ahead of the car, 34 m wide. Dark = no data.", X_BEV, Y_BEV + PH + 26, 15, INK2)
    text(base, "Thin white lines: the tele camera sees the road between them.", X_BEV, Y_BEV + PH + 48, 15, INK2)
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
        for k, (key, fan) in enumerate((("gt", None), ("tele", V.fan), ("wide", None))):
            x = X_BEV + k * (PW + 12)
            fr[Y_BEV:Y_BEV + PH, x:x + PW] = bev(M[key][i])
            decorate(fr, x, fan)
        text(fr, f"{t / FPS:4.1f} s", 912, 40, 20, INK2, right=True)
        wr.send(fr.tobytes())
    wr.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/m1_v3_tele/ckpt_best.pt")
    ap.add_argument("--results", default="core/m1_v3_tele", help="saved results with the variants nominal and wide_only")
    ap.add_argument("--refs", default="core/m1_v2_T,core/blend_v1", help="results shown beside it on the last card")
    ap.add_argument("--clips-of", default="evidence__blend_v1", help="take the clips of this earlier video")
    ap.add_argument("--clips", default="", help="comma-separated sha12 instead")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    name = Path(a.ckpt).parent.name
    videos = paths.MEDIA / "videos"
    res = json.loads((EVAL_ROOT / a.results / "results.json").read_text())["variants"]
    ref = {"tele": res["nominal"]["modes"]["m1"], "wide": res["wide_only"]["modes"]["m1"]}
    per = {k: {r["sha12"]: r["m1"]["mIoU"] for r in res[v]["per_clip"]} for k, v in (("tele", "nominal"), ("wide", "wide_only"))}
    n_all = len(per["tele"])
    ids = (a.clips.split(",") if a.clips else
           [c["sha12"] for c in json.loads((videos / f"{a.clips_of}.json").read_text())["clips"]])
    out = Path(a.out) if a.out else videos / f"evidence__{name}.mp4"
    tmp = paths.ROOT / "cache" / f"segments_{out.stem}"
    tmp.mkdir(parents=True, exist_ok=True)
    recs = {r.sha12: r for s in ("eval", "train") for r in available(s) if r.sha12 in ids}
    model = load_checkpoint(str(paths.ROOT / a.ckpt))[0]
    second = model.cfg.extra["prep"]["second"]

    segs = [tmp / "000_intro.mp4"]
    card(segs[0], "Road maps from two front cameras: wide + tele", [
        f"{len(ids)} complete clips, each about 20 seconds, in real time.", "",
        "# How the clips were chosen",
        "These clips were chosen by hand." if a.clips else
        "The same clips as in the first evidence video, in the same order: from its best to its worst score.",
        "None of the evaluation clips was used for training.", "",
        "# What you see",
        "Left: the tele and the wide camera with our map painted on the road, and the scores.",
        "Right: the labels, our map from both cameras, and our map from the wide camera only.",
        "Both maps come from the same network. For \"wide only\" its tele camera is switched off.", "",
        "# Setup",
        "The single-frame model trained with wide + tele. It has no memory of earlier frames.",
        "The memory model with the tele camera is still in training and is not shown here."], 10)
    index, t0 = [], 10.0
    for k, sha in enumerate(ids):
        seg = tmp / f"{k + 1:03d}_{sha}.mp4"
        segs.append(seg)
        meta = seg.with_suffix(".json")
        if not meta.exists():
            rec = recs[sha]
            V = Views(rec, second)
            M = run_maps(model, rec, V, a.max_frames)
            s = {n: M["sum"][n]["mIoU"] for n in BOTH}
            same, saved = None, EVAL_ROOT / a.results / "preds" / f"{sha}.npz"
            if saved.exists():
                z = np.load(saved)
                row, cls = {int(t): i for i, t in enumerate(z["frames"])}, z["m1_cls"]
                same = float(np.mean([(cls[row[t]] == m).mean() for t, m in zip(M["frames"], M["map02"]) if t in row]))
            render_clip(seg, rec, V, M, f"Clip {k + 1} of {len(ids)}: score {s['tele']:.2f} with tele, {s['wide']:.2f} wide only",
                        ref, n_all)
            meta.write_text(json.dumps({"sha12": sha, "mIoU": s["tele"], "mIoU_wide": s["wide"], "frames": len(M["frames"]),
                                        "no_tele": M["has"].count(False), "suite_mIoU": per["tele"].get(sha),
                                        "suite_mIoU_wide": per["wide"].get(sha), "same_as_suite": same}))
            del M
        m = json.loads(meta.read_text())
        index.append({**m, "start_s": t0})
        print(f"{k + 1}/{len(ids)} {sha} starts {int(t0 // 60)}:{t0 % 60:04.1f}  mIoU {m['mIoU']:.4f} (suite {m['suite_mIoU']})  "
              f"wide only {m['mIoU_wide']:.4f} (suite {m['suite_mIoU_wide']})  same cells {m['same_as_suite']}  "
              f"frames without tele {m['no_tele']}", flush=True)
        t0 += m["frames"] / FPS

    def row(title, s):
        return [title, f"{s['mIoU']:.3f}"] + [f"{s['by_range'][b]['mIoU']:.3f}" for b in ("0-20m", "40-60m", "60-100m")]
    titles = {"m1_v2": "Older model, wide only", "m1_v2_T": "Older model, wide only", "blend_v1": "Combined map of the first video"}
    rows = [["", "All distances", "0 to 20 m", "40 to 60 m", "60 to 100 m"], row("Wide + tele (this video)", ref["tele"]),
            row("Same model, wide only", ref["wide"])]
    lines = ["Scores are mean IoU over the 7 classes: 1 is a perfect match with the labels.", "",
             "# What the tele camera does",
             f"It raises the score on {sum(per['tele'][c] > per['wide'][c] for c in per['tele'])} of {n_all} clips.",
             f"Lane lines: {ref['tele']['iou']['lane-line']:.3f} with the tele camera, {ref['wide']['iou']['lane-line']:.3f} without."]
    for r in [r for r in a.refs.split(",") if r]:
        n = Path(r).name
        md = json.loads((EVAL_ROOT / r / "results.json").read_text())["variants"]["nominal"]["modes"]
        s = md[next(iter(md))]
        rows.append(row(titles.get(n, n), s))
        if n == "blend_v1" and s["by_range"]["0-20m"]["mIoU"] > ref["tele"]["by_range"]["0-20m"]["mIoU"]:
            lines.append("Close to the car the combined map of the first video is still better: it has a memory, this model does not.")
    segs.append(tmp / "999_summary.mp4")
    card(segs[-1], f"Results on all {n_all} evaluation clips", lines, 10, rows)
    lst = tmp / "list.txt"
    lst.write_text("".join(f"file '{s}'\n" for s in segs))
    part = out.with_suffix(".part.mp4")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", "-movflags", "+faststart", str(part)], check=True)
    part.replace(out)
    out.with_suffix(".json").write_text(json.dumps({"ckpt": a.ckpt, "results": a.results, "clips": index}, indent=1))
    for f in segs + [s.with_suffix(".json") for s in segs[1:-1]] + [lst]:
        f.unlink()
    tmp.rmdir()
    print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB)", flush=True)


if __name__ == "__main__":
    main()
