#!/usr/bin/env python
"""Object masks for the front camera from the corpus obstacle tracks (agents/obstacle_offline: autolabelled 3D
cuboids of vehicles, people, riders, trailers, ...).

  python scripts/data/build_objmask.py --sets eval [--limit N] [--draw-dir DIR --draw-frames 147]

Per GT frame t (camera time t_img_us) and per track: the cuboid samples carry their own (LiDAR) timestamps, in the
rig frame of that instant.  Each sample is moved to the world with the ego pose at its timestamp (interpolated
between the 10 Hz GT poses), the track's centre is interpolated in the world to the camera time (or the nearest
sample is taken), and the box is brought into the rig frame of frame t.  Points on its surface are projected with
the clip's f-theta front camera; the convex hull of the points in front of the camera is one polygon.

Output: data/objmask/<sha12>.npz with the polygons of every frame in source-image pixels (1920 x 1080):
  xy (K, 2) float32, off (P + 1,) int64 polygon offsets into xy, frame (P,) int16, cls (P,) int8 (index into CLASSES)
Masks are rasterised when loaded (tanitmap/data/objmask.py).  Used to keep objects out of the colour observation
(an on-board detector would provide such boxes) and to score the colour map on the cells objects cover.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap.data import calib, corpus, obstacles  # noqa: E402
from tanitmap.data.datasets import GTPACK, available  # noqa: E402
from tanitmap.data.jpk import JpkReader  # noqa: E402
from tanitmap.data.objmask import OBJMASK, VERSION  # noqa: E402
from tanitmap.geometry.project import project  # noqa: E402


def surface_points(n: int = 5) -> np.ndarray:
    """Unit-cube surface lattice ([-0.5, 0.5]^3), (M, 3)."""
    g = np.linspace(-0.5, 0.5, n)
    pts = []
    for ax in range(3):
        for side in (-0.5, 0.5):
            a, b = np.meshgrid(g, g, indexing="ij")
            p = np.zeros((a.size, 3))
            p[:, ax] = side
            others = [k for k in range(3) if k != ax]
            p[:, others[0]], p[:, others[1]] = a.ravel(), b.ravel()
            pts.append(p)
    return np.unique(np.concatenate(pts).round(6), axis=0)


UNIT = surface_points()


def build_clip(rec, rig_cpu) -> dict | None:
    g = JpkReader(GTPACK / f"{rec.sha12}.gtk")
    T_wr = np.asarray(g.header["T_world_rig"], np.float64)
    tb = obstacles.rows(rec.clip_id)
    if tb is None:
        return None
    per_frame, n_tracks = obstacles.frame_boxes(g.header["t_img_us"], T_wr, tb)
    xy_all, off, frames, classes = [], [0], [], []
    for fi, boxes in enumerate(per_frame):
        if not boxes:
            continue
        Tinv = np.linalg.inv(T_wr[fi])
        P = []
        for c, R, s, *_ in boxes:
            pw = (UNIT * s) @ R.T + c
            P.append(pw @ Tinv[:3, :3].T + Tinv[:3, 3])
        P = torch.tensor(np.stack(P), dtype=torch.float32)                   # (nb, M, 3) rig frame of frame t
        uv, _, theta, pc = project(rig_cpu, P.reshape(1, -1, 3))
        uv = uv[0, 0].reshape(len(boxes), -1, 2).numpy()
        front = ((pc[0, 0, :, 2] > 0.2) & (theta[0, 0] < rig_cpu["max_theta"][0, 0]))   # in front, inside the lens cone
        front = front.reshape(len(boxes), -1).numpy()
        W, H = rig_cpu["size"][0, 0].tolist()
        for b, (_, _, _, cl, *_) in enumerate(boxes):
            q = uv[b][front[b]]
            if len(q) < 3:
                continue
            q = np.clip(q, [-W, -H], [2 * W, 2 * H])
            if q[:, 0].max() < 0 or q[:, 0].min() > W or q[:, 1].max() < 0 or q[:, 1].min() > H:
                continue
            hull = cv2.convexHull(q.astype(np.float32))[:, 0]
            xy_all.append(hull)
            off.append(off[-1] + len(hull))
            frames.append(fi)
            classes.append(cl)
    return {"xy": np.concatenate(xy_all).astype(np.float32) if xy_all else np.zeros((0, 2), np.float32),
            "off": np.array(off, np.int64), "frame": np.array(frames, np.int16), "cls": np.array(classes, np.int8),
            "n_frames": len(per_frame), "n_tracks": n_tracks}


def draw(rec, d: dict, t: int, out: Path):
    from tanitmap.data.objmask import rasterise
    J = JpkReader(rec.frames_path())
    img = cv2.imdecode(np.frombuffer(J.raw(t), np.uint8), cv2.IMREAD_COLOR)
    m = rasterise(d, t, img.shape[:2], J.header.get("scale", 0.5), J.header.get("crop_top", 0) or 0)
    over = img.copy()
    over[m > 0] = (0.45 * over[m > 0] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
    cv2.imwrite(str(out), np.concatenate([img, over], 0), [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="eval")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--clips", default="", help="comma-separated sha12 list instead of --sets")
    ap.add_argument("--colormap-only", action="store_true", help="only clips with a colour target")
    ap.add_argument("--draw-dir", default="")
    ap.add_argument("--draw-frames", default="")
    a = ap.parse_args()
    if a.clips:
        want = set(a.clips.split(","))
        recs = [r for s in ("eval", "train") for r in available(s) if r.sha12 in want]
    else:
        recs = [r for s in a.sets.split(",") for r in available(s)]
    if a.colormap_only:
        from tanitmap.data.colormap import has_colormap
        recs = [r for r in recs if has_colormap(r.sha12)]
    if a.limit:
        recs = recs[:a.limit]
    OBJMASK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for n, rec in enumerate(recs):
        c = calib.cam_arrays(rec.clip_id, corpus.FRONT, 1.0)
        rig = {k: (torch.as_tensor(v).long()[None, None] if k == "kind" else
                   torch.as_tensor(v, dtype=torch.float32)[None, None]) for k, v in c.items()}
        d = build_clip(rec, rig)
        if d is None:
            print(json.dumps({"sha12": rec.sha12, "skipped": "no obstacle file"}), flush=True)
            continue
        np.savez_compressed(OBJMASK / f"{rec.sha12}.npz", xy=d["xy"], off=d["off"], frame=d["frame"], cls=d["cls"],
                            version=VERSION)
        print(json.dumps({"i": n, "n": len(recs), "sha12": rec.sha12, "polys": int(len(d["frame"])),
                          "tracks": d["n_tracks"], "s": round(time.time() - t0, 1)}), flush=True)
        if a.draw_dir and a.draw_frames:
            Path(a.draw_dir).mkdir(parents=True, exist_ok=True)
            for t in (int(v) for v in a.draw_frames.split(",")):
                draw(rec, d, t, Path(a.draw_dir) / f"{rec.sha12}_t{t}.jpg")
    print(json.dumps({"done": len(recs), "total_s": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
