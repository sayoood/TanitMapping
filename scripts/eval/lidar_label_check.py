#!/usr/bin/env python
"""Independent check of the semantic labels (and of the models' maps) with the LiDAR BEV ground truth.

  python scripts/eval/lidar_label_check.py --name eval_v1 [--sets eval] [--preds core/m1_v1:m1,core/m2_v2:m2]
         [--max-clips N] [--draw 00213e99adca:60,120]

The LiDAR grids (data/corpus/lidar_bev_gt, rig frame, 0.5 m cells, x 0..60 m, y -16..16 m, the GT frames' time axis)
mark a cell occupied when it holds returns 0.3 to 3 m above the road plane with >= 0.3 m vertical spread: kerbs are
too low to count, guard rails, walls, posts, vegetation and vehicles count.  The LiDAR never reaches a model; it is
only a reference here.

Per frame and 0.5 m cell (LiDAR label valid, cell observed by the LiDAR and in the front camera's view, >= half of
its 0.1 m GT sub-cells seen): the GT class is the majority class of the sub-cells, the cell is
  static    occupied, outside every obstacle-track box footprint (dilated by one cell): a solid structure
  moving    occupied, inside the footprint of a vehicle moving faster than 2 m/s (traffic: the ground under it is
            road)
  parked    occupied, inside any other box footprint (parked vehicles, pedestrians, short tracks: road or not)
  free      not occupied
Reported, for the GT and for each model's map on the same cells:
  per class and range band, the share of static cells (a road-surface label on a static cell: the road label
    reaches onto a structure, or a LiDAR artefact; edge, verge and no-class labels are expected there);
  road_on_static     of all static cells, the share labelled road surface;
  road_static_rate   of the road-surface cells, the share on static cells; "_interior": road cells whose 3 x 3
                     neighbourhood is road too (a 0.5 m cell on the road border holds road and the wall or post
                     beside it; inside the road a static cell is a label error or a LiDAR artefact);
  road_under_moving  of the cells under moving traffic, the share labelled road surface (holes in the road label
                     where traffic hid the ground);
  edge_at_barrier    of the static cells next to free road (a structure bordering the road: guard rail, wall, high
                     kerb with posts), the share with a non-drivable-edge label within one cell (0.5 m): recall of
                     the edge class at real barriers (thin class: any sub-cell counts).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap import paths  # noqa: E402
from tanitmap.data import obstacles  # noqa: E402
from tanitmap.data.datasets import GTPACK, available  # noqa: E402
from tanitmap.data.jpk import JpkReader  # noqa: E402
from tanitmap.geometry.bev import CLASS_NAMES, CLASS_COLORS, N_CLASSES, NOT_SEEN, ROAD_SURFACE  # noqa: E402

LIDAR = paths.CORPUS / "lidar_bev_gt"
CELL, XMAX, YH = 0.5, 60.0, 16.0                 # LiDAR cartesian grid
NR, NC = 120, 64
F = 5                                            # 0.1 m GT sub-cells per LiDAR cell side
C0 = int(round((30.0 - YH) / 0.1))               # first GT column inside the LiDAR grid (GT y half-width 30 m)
BANDS = ((0, 20), (20, 40), (40, 60))
ROAD = np.zeros(N_CLASSES, bool)
ROAD[list(ROAD_SURFACE)] = True
EDGE = CLASS_NAMES.index("non-drivable-edge")
MOVING_MS = 2.0
VEHICLES = {obstacles.CLASSES.index(c) for c in ("automobile", "heavy_truck", "trailer", "bus")}
STATES = ("static", "moving", "parked", "free")
K3 = np.ones((3, 3), np.uint8)


def gt_codes(g: JpkReader, t: int) -> np.ndarray:
    h, w = g.header["shape"]
    return np.frombuffer(zlib.decompress(g.raw(t)), np.uint8).reshape(h, w)


def to_cells(codes01: np.ndarray, need_seen: bool = True):
    """(1000, 600) codes at 0.1 m -> (NR, NC) majority class, validity (>= half of the sub-cells seen) and
    (NR, NC) bool: some sub-cell is non-drivable edge."""
    c = codes01[:NR * F, C0:C0 + NC * F].reshape(NR, F, NC, F).transpose(0, 2, 1, 3).reshape(NR, NC, F * F)
    seen = c != NOT_SEEN
    cnt = np.stack([((c == k) & seen).sum(-1) for k in range(N_CLASSES)], -1)
    cls = cnt.argmax(-1).astype(np.uint8)
    ok = seen.sum(-1) >= (F * F + 1) // 2 if need_seen else np.ones((NR, NC), bool)
    return cls, ok, cnt[..., EDGE] > 0


def footprints(boxes, T: np.ndarray) -> np.ndarray:
    """(NR, NC) bool: cells touched by any box footprint, dilated by one cell."""
    m = np.zeros((NR * F, NC * F), np.uint8)
    if not boxes:
        return np.zeros((NR, NC), bool)
    for b in boxes:
        xy = obstacles.footprint_rig(b, T)
        pix = np.stack([(xy[:, 1] + YH) / 0.1, xy[:, 0] / 0.1], -1)          # (col, row) at 0.1 m
        if pix[:, 1].max() < 0 or pix[:, 1].min() > NR * F or np.abs(xy[:, 1]).min() > YH + 2:
            continue
        cv2.fillPoly(m, [np.round(pix * 4).astype(np.int32)], 1, shift=2)
    cell = m.reshape(NR, F, NC, F).max((1, 3))
    return cv2.dilate(cell, K3) > 0


def pred_cells(cls02: np.ndarray):
    """(500, 300) classes at 0.2 m -> (NR, NC) majority class at 0.5 m (via 0.1 m) and edge presence."""
    up = np.repeat(np.repeat(cls02, 2, 0), 2, 1)
    cls, _, edge = to_cells(up, need_seen=False)
    return cls, edge


def dil(m: np.ndarray) -> np.ndarray:
    return cv2.dilate(m.astype(np.uint8), K3) > 0


class Acc:
    def __init__(self):
        self.n = np.zeros((N_CLASSES, len(BANDS), len(STATES)), np.int64)   # class x band x state
        self.barrier = np.zeros((len(BANDS), 2), np.int64)                   # band x {barrier cells, with edge}
        self.interior = np.zeros((len(BANDS), 2), np.int64)                  # band x {interior road, static}

    def add(self, cls, edge, state, valid, band, barrier):
        road = valid & ROAD[cls]
        inner = road & (cv2.erode(road.astype(np.uint8), K3, borderValue=0) > 0)
        for b in range(len(BANDS)):
            v = valid & (band == b)
            for s in range(len(STATES)):
                vv = v & (state == s)
                if vv.any():
                    self.n[:, b, s] += np.bincount(cls[vv], minlength=N_CLASSES)[:N_CLASSES]
            bb = barrier & (band == b)
            self.barrier[b] += (int(bb.sum()), int((bb & dil(edge)).sum()))
            ib = inner & (band == b)
            self.interior[b] += (int(ib.sum()), int((ib & (state == 0)).sum()))

    def summary(self) -> dict:
        n = self.n
        tot = n.sum(-1)
        out = {"per_class": {}, "bands_m": [list(b) for b in BANDS], "states": list(STATES)}
        for k in range(N_CLASSES):
            out["per_class"][CLASS_NAMES[k]] = {
                "cells": int(tot[k].sum()),
                "static_share": float(n[k, :, 0].sum() / max(1, tot[k].sum())),
                "static_share_by_band": [float(n[k, b, 0] / max(1, tot[k, b])) for b in range(len(BANDS))],
                "moving_share": float(n[k, :, 1].sum() / max(1, tot[k].sum())),
                "parked_share": float(n[k, :, 2].sum() / max(1, tot[k].sum()))}
        st = n[:, :, 0]
        mv, pk = n[:, :, 1], n[:, :, 2]
        out["road_on_static"] = float(st[ROAD].sum() / max(1, st.sum()))
        out["road_on_static_by_band"] = [float(st[ROAD, b].sum() / max(1, st[:, b].sum())) for b in range(len(BANDS))]
        out["road_static_rate"] = float(st[ROAD].sum() / max(1, tot[ROAD].sum()))
        out["road_static_rate_by_band"] = [float(st[ROAD, b].sum() / max(1, tot[ROAD, b].sum()))
                                           for b in range(len(BANDS))]
        it = self.interior
        out["road_static_rate_interior"] = float(it[:, 1].sum() / max(1, it[:, 0].sum()))
        out["road_static_rate_interior_by_band"] = [float(it[b, 1] / max(1, it[b, 0])) for b in range(len(BANDS))]
        out["road_under_moving"] = float(mv[ROAD].sum() / max(1, mv.sum()))
        out["road_under_moving_by_band"] = [float(mv[ROAD, b].sum() / max(1, mv[:, b].sum()))
                                            for b in range(len(BANDS))]
        out["class_under_moving"] = {CLASS_NAMES[k]: float(mv[k].sum() / max(1, mv.sum())) for k in range(N_CLASSES)}
        out["road_under_parked"] = float(pk[ROAD].sum() / max(1, pk.sum()))
        bar = self.barrier
        out["edge_at_barrier"] = float(bar[:, 1].sum() / max(1, bar[:, 0].sum()))
        out["edge_at_barrier_by_band"] = [float(bar[b, 1] / max(1, bar[b, 0])) for b in range(len(BANDS))]
        out["barrier_cells"] = int(bar[:, 0].sum())
        out["static_cells"] = int(st.sum())
        out["moving_cells"] = int(mv.sum())
        out["parked_cells"] = int(pk.sum())
        out["cells"] = int(tot.sum())
        return out


def draw(codes01, occ, f_mov, foot, valid, out: Path):
    """GT classes (0.1 m) with LiDAR static cells (whitened) and occupied cells in the footprints of moving (magenta
    outline) and other boxes (cyan outline); cells not checked (not observed / out of view / not seen) darkened;
    forward up, left on the left."""
    c = codes01[:NR * F, C0:C0 + NC * F]
    rgb = np.zeros(c.shape + (3,), np.uint8) + 12
    for k in range(N_CLASSES):
        rgb[c == k] = CLASS_COLORS[k]
    up = lambda m: np.repeat(np.repeat(m, F, 0), F, 1)  # noqa: E731
    st = up(occ & ~foot & valid)
    rgb[st] = (0.35 * rgb[st] + 0.65 * 255).astype(np.uint8)
    for m, col in ((occ & foot & ~f_mov & valid, (0, 255, 255)), (occ & f_mov & valid, (255, 0, 255))):
        edge = cv2.morphologyEx(up(m).astype(np.uint8), cv2.MORPH_GRADIENT, K3) > 0
        rgb[edge] = col
    rgb[~up(valid)] = (0.4 * rgb[~up(valid)]).astype(np.uint8)
    img = cv2.resize(rgb[::-1, ::-1], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(out), img[:, :, ::-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--sets", default="eval")
    ap.add_argument("--preds", default="", help="comma list suite/solution:mode of saved eval predictions")
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--draw", default="", help="sha12:t1,t2 frames to draw to media/checks/lidar/")
    a = ap.parse_args()
    recs = [r for s in a.sets.split(",") for r in available(s) if (LIDAR / f"{r.clip_id}.bevgt.npz").exists()]
    if a.max_clips:
        recs = recs[:a.max_clips]
    preds = [p.split(":") for p in a.preds.split(",") if p]
    draw_sha, draw_t = (a.draw.split(":")[0], {int(v) for v in a.draw.split(":")[1].split(",")}) if a.draw else ("", set())
    acc = {"gt": Acc(), **{f"{s}:{m}": Acc() for s, m in preds}}
    band = np.repeat((np.arange(NR) * CELL // 20).clip(0, len(BANDS) - 1).astype(np.int64)[:, None], NC, 1)
    t0, n_frames, n_no_obst = time.time(), 0, 0
    for n, rec in enumerate(recs):
        L = np.load(LIDAR / f"{rec.clip_id}.bevgt.npz", allow_pickle=True)
        g = JpkReader(GTPACK / f"{rec.sha12}.gtk")
        t_img = np.asarray(g.header["t_img_us"])
        if len(L["t_img_us"]) != len(t_img) or np.abs(L["t_img_us"] - t_img).max() > 1000:
            print(json.dumps({"sha12": rec.sha12, "skipped": "time axis differs"}), flush=True)
            continue
        T_wr = np.asarray(g.header["T_world_rig"], np.float64)
        tb = obstacles.rows(rec.clip_id)
        if tb is None or len(tb) == 0:
            n_no_obst += 1
            per_frame = [[] for _ in t_img]
        else:
            per_frame = obstacles.frame_boxes(t_img, T_wr, tb)[0]
        P = {}
        for s, m in preds:
            f = paths.RUNS / "eval" / s / "preds" / f"{rec.sha12}.npz"
            if f.exists():
                try:
                    z = np.load(f)
                    P[f"{s}:{m}"] = (dict(zip(z["frames"].tolist(), range(len(z["frames"])))), z[f"{m}_cls"])
                except Exception as e:  # noqa: BLE001  (a file being rewritten by a running eval)
                    print(json.dumps({"sha12": rec.sha12, "pred": s, "error": str(e)[:80]}), flush=True)
        camvis = L["cart_cam_vis"] >= 128
        for t in range(len(t_img)):
            if not L["label_valid"][t]:
                continue
            cls, ok, edge = to_cells(gt_codes(g, t))
            occ = L["cart_occ"][t]
            boxes = per_frame[t]
            mov = [b[3] in VEHICLES and b[4] > MOVING_MS for b in boxes]       # NaN speed -> not moving
            f_mov = footprints([b for b, m in zip(boxes, mov) if m], T_wr[t])
            f_all = f_mov | footprints([b for b, m in zip(boxes, mov) if not m], T_wr[t])
            valid = ok & L["cart_observed"][t] & camvis
            state = np.where(~occ, 3, np.where(~f_all, 0, np.where(f_mov, 1, 2)))
            # a structure bordering the road: static, next to a free cell the GT calls road (the same cells for
            # every map, so the edge recall of the maps is comparable)
            barrier = valid & (state == 0) & dil(valid & (state == 3) & ROAD[cls])
            acc["gt"].add(cls, edge, state, valid, band, barrier)
            for key, (fmap, arr) in P.items():
                if t in fmap:
                    pc, pe = pred_cells(arr[fmap[t]])
                    acc[key].add(pc, pe, state, valid, band, barrier)
            n_frames += 1
            if rec.sha12 == draw_sha and t in draw_t:
                d = paths.MEDIA / "checks" / "lidar"
                d.mkdir(parents=True, exist_ok=True)
                draw(gt_codes(g, t), occ, f_mov, f_all, valid, d / f"{rec.sha12}_t{t}.png")
        if n % 10 == 0:
            print(json.dumps({"i": n, "n": len(recs), "sha12": rec.sha12, "frames": n_frames,
                              "s": round(time.time() - t0, 1)}), flush=True)
    res = {"name": a.name, "sets": a.sets, "clips": len(recs), "frames": n_frames, "clips_without_tracks": n_no_obst,
           "grid": {"cell_m": CELL, "x_max_m": XMAX, "y_half_m": YH},
           "maps": {k: v.summary() for k, v in acc.items()}}
    out = paths.RUNS / "eval" / "lidar_check" / f"{a.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    for k, v in res["maps"].items():
        print(f"{k:22s} road-on-static {v['road_on_static']:.3f} {[round(x, 3) for x in v['road_on_static_by_band']]}"
              f" | road static-rate {v['road_static_rate']:.4f} interior {v['road_static_rate_interior']:.4f}"
              f" | road under moving {v['road_under_moving']:.3f} parked {v['road_under_parked']:.3f}"
              f" | edge at barrier {v['edge_at_barrier']:.3f} {[round(x, 3) for x in v['edge_at_barrier_by_band']]}",
              flush=True)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
