#!/usr/bin/env python
"""Motion-graphics explainer of the TanitMap architecture (dataset-free: synthetic road, rig and geometry only).

  python scripts/viz/explainer_video.py [--fps 30] [--out media/explainer/tanitmap_explainer.mp4] [--scene N]

Scenes
  1  title
  2  any rig: 1 -> 3 -> 7 cameras of different types look at the same BEV grid
  3  Geometry-Grounded Set Lifting: one cell, its set of (camera, elevation) samples, softmax pooling;
     a camera that does not see the cell is ignored (non-interference)
  4  elevation-angle hypotheses vs. metric heights (side view): constant pixel spacing at every range
  5  Jacobian Footprint Encoding: the same metre covers different pixel counts in different cameras
  6  Mode 2 (learned filter: warp, correct, update) vs Mode 3 (world canvas, register, log-linear pool)
  7  deployment: rig compilation -> TensorRT engine; latency from runs/eval/latency if available
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Wedge  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap import paths  # noqa: E402

BG = "#111318"
FG = "#e8e8ec"
DIM = "#6b6f7a"
ACC = ["#4f8cff", "#ffb347", "#5fd38d", "#ff6b8b", "#c38bff", "#3fd0d0", "#f2e14c"]
CLS = {"drv": "#4272c4", "lane": "#ffd600", "edge": "#e61e1e", "walk": "#6fbf73", "xw": "#00d2d2"}
W, H = 19.2, 10.8


def ease(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def seg(u: float, a: float, b: float) -> float:
    return ease((u - a) / max(1e-6, b - a))


def new_ax(fig):
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), W, H, color=BG, zorder=-10))
    return ax


def title(ax, s, sub=None, a=1.0):
    ax.text(0.7, H - 0.9, s, color=FG, fontsize=30, fontweight="bold", alpha=a, va="top")
    if sub:
        ax.text(0.72, H - 1.75, sub, color=DIM, fontsize=17, alpha=a, va="top")


# ------------------------------------------------------------------ synthetic road in BEV (metres, x fwd, y left)
def road_center(x):
    return 2.5 * np.sin(x / 38.0)


def draw_bev_road(ax, ox, oy, s, xmax=60, a=1.0, z=0, top=H - 2.4, shift=0.0, xmin=0.0):
    """Top-down road, forward = up, s = figure units per metre (clipped below `top`).  The ego is at world
    distance `shift` and is drawn at (ox, oy); the road is shown from shift + xmin to shift + xmax."""
    xmax = min(xmax, (top - oy) / s)
    xs = np.linspace(shift + xmin, shift + xmax, 240)                   # world distance along the road
    c = road_center(xs)
    Y = oy + (xs - shift) * s
    for off in (-7.5, 7.5):
        ax.plot(ox - (c + off) * s, Y, color=CLS["walk"], lw=9 * s * 3, alpha=0.35 * a, solid_capstyle="butt",
                zorder=z)
    poly = np.concatenate([np.stack([ox - (c - 6) * s, Y], 1), np.stack([ox - (c + 6) * s, Y], 1)[::-1]])
    ax.add_patch(Polygon(poly, color=CLS["drv"], alpha=0.55 * a, zorder=z))
    for off in (-6, 6):
        ax.plot(ox - (c + off) * s, Y, color=CLS["edge"], lw=2, alpha=a, zorder=z + 1)
    for off in (-2, 2):
        for k in range(int(xs[0] // 6) * 6, int(xs[-1]) + 1, 6):
            m = (xs >= k) & (xs < k + 3)
            if m.sum() > 1:
                ax.plot(ox - (c[m] + off) * s, Y[m], color=CLS["lane"], lw=2.2, alpha=a, zorder=z + 1)
    for k0 in range(42, int(xs[-1]) + 1, 70):
        if k0 < xs[0] or k0 + 3.5 > xs[-1]:
            continue
        for j in range(-5, 6):
            yy = road_center(k0) + j
            ax.add_patch(Rectangle((ox - (yy + 0.35) * s, oy + (k0 - shift) * s), 0.7 * s, 3.5 * s, color=CLS["xw"],
                                   alpha=0.9 * a, zorder=z + 1))


def car(ax, x, y, s, a=1.0, z=5):
    ax.add_patch(FancyBboxPatch((x - 0.95 * s, y - 2.6 * s), 1.9 * s, 4.6 * s, boxstyle=f"round,pad={0.2 * s}",
                                color="#d9dce3", alpha=a, zorder=z))
    ax.add_patch(Rectangle((x - 0.75 * s, y + 0.3 * s), 1.5 * s, 1.0 * s, color="#3a3f4b", alpha=a, zorder=z + 1))


CAMS7 = [  # (name, mount x, mount y, yaw deg, hfov deg, kind)
    ("front wide f-theta 120", 1.9, 0.0, 0, 120, "f-theta"),
    ("cross left 120", 1.8, 0.9, 60, 120, "f-theta"),
    ("cross right 120", 1.8, -0.9, -60, 120, "f-theta"),
    ("rear left 70", -0.6, 0.9, 140, 70, "pinhole"),
    ("rear right 70", -0.6, -0.9, -140, 70, "pinhole"),
    ("rear tele 30", -2.2, 0.0, 180, 30, "pinhole"),
    ("front tele 30", 2.0, 0.0, 0, 30, "pinhole"),
]


def frustum(ax, cx, cy, s, cam, rng=18, a=0.25, col="#4f8cff", z=3):
    _, mx, my, yaw, fov, _ = cam
    px, py = cx - my * s, cy + mx * s
    th1 = 90 + yaw - fov / 2
    ax.add_patch(Wedge((px, py), rng * s, th1, th1 + fov, color=col, alpha=a, zorder=z, lw=0))
    ax.add_patch(Circle((px, py), 0.22 * s * 3, color=col, zorder=z + 3))


# ------------------------------------------------------------------ scenes
def scene_title(ax, u):
    a = seg(u, 0, 0.25)
    ax.text(W / 2, H / 2 + 1.2, "TanitMap", color=FG, fontsize=64, fontweight="bold", ha="center", alpha=a)
    ax.text(W / 2, H / 2 - 0.2, "rig-agnostic, real-time camera mapping of road infrastructure", color=DIM,
            fontsize=24, ha="center", alpha=seg(u, 0.15, 0.4))
    items = ["one model for 1, 3 or 7 cameras of any type, without retraining",
             "learned map prior fills what no camera sees",
             "Mode 1 single frame  |  Mode 2 learned filter  |  Mode 3 world aggregation",
             "< 100 ms on Jetson Thor"]
    for i, s in enumerate(items):
        ax.text(W / 2, H / 2 - 1.6 - 0.7 * i, s, color=FG, fontsize=18, ha="center", alpha=seg(u, 0.35 + 0.1 * i, 0.5 + 0.1 * i))


def scene_rigs(ax, u):
    title(ax, "Any rig, same weights", "the cameras are an input: each one brings its own projection function")
    s = 0.105
    cx, cy = W * 0.36, 1.9
    draw_bev_road(ax, cx, cy, s, xmax=75, top=H - 2.3)
    car(ax, cx, cy, s * 1.6)
    n = 1 if u < 0.33 else (3 if u < 0.66 else 7)
    loc = (u % 0.333) / 0.333
    for i in range(n):
        a = 0.28 * (seg(loc, 0, 0.4) if i >= (0 if n == 1 else (1 if n == 3 else 3)) else 1)
        frustum(ax, cx, cy, s * 1.6, CAMS7[i], rng=40 if CAMS7[i][4] < 60 else 22, a=a, col=ACC[i])
    # legend
    x0, y0 = W * 0.66, H - 3.0
    ax.text(x0, y0 + 0.6, f"{n} camera{'s' if n > 1 else ''}", color=FG, fontsize=26, fontweight="bold")
    for i in range(n):
        ax.add_patch(Circle((x0 + 0.2, y0 - 0.55 * i - 0.25), 0.14, color=ACC[i]))
        ax.text(x0 + 0.55, y0 - 0.55 * i - 0.36, f"{CAMS7[i][0]}   ({CAMS7[i][5]})", color=FG, fontsize=15)
    ax.text(x0, 1.6, "per-cell view count stays 1-3 even with 7 cameras\n-> the BEV network sees in-distribution inputs",
            color=DIM, fontsize=15)


def scene_gsl(ax, u):
    title(ax, "Geometry-Grounded Set Lifting", "every BEV cell asks every camera through that camera's own projection")
    s = 0.1
    cx, cy = W * 0.26, 1.7
    draw_bev_road(ax, cx, cy, s, xmax=80, a=0.55, top=H - 2.3)
    car(ax, cx, cy, s * 1.6)
    cams = [CAMS7[0], CAMS7[1], CAMS7[2], CAMS7[5]]
    for i, cam in enumerate(cams):
        frustum(ax, cx, cy, s * 1.6, cam, rng=24, a=0.12, col=ACC[i])
    gx, gy = 6.0, 20.0                                        # cell (y left, x fwd) in metres
    px, py = cx - gx * s, cy + gy * s
    a = seg(u, 0.05, 0.2)
    ax.add_patch(Rectangle((px - 0.15, py - 0.15), 0.3, 0.3, color="#ffffff", alpha=a, zorder=10))
    ax.text(px - 0.3, py + 0.35, "cell g", color=FG, fontsize=15, ha="right", alpha=a)
    sees = [True, True, False, False]
    for i, cam in enumerate(cams):
        b = seg(u, 0.18 + 0.08 * i, 0.3 + 0.08 * i)
        mx, my = cam[1], cam[2]
        qx, qy = cx - my * s * 1.6, cy + mx * s * 1.6
        if sees[i]:
            ax.add_patch(FancyArrowPatch((qx, qy), (px, py), arrowstyle="-", color=ACC[i], lw=2.2, alpha=b, zorder=9))
        else:
            ax.add_patch(FancyArrowPatch((qx, qy), (px, py), arrowstyle="-", color=DIM, lw=1.2, ls="--", alpha=0.6 * b,
                                         zorder=9))
    # set panel
    x0, y0 = W * 0.5, H - 3.0
    c = seg(u, 0.4, 0.55)
    ax.text(x0, y0 + 0.5, "the cell's set  S_g = {(feature, geometry) : camera i sees g at elevation k}", color=FG,
            fontsize=16, alpha=c)
    rows = [(0, k) for k in range(5)] + [(1, k) for k in range(5)]
    logits = np.array([0.3, 1.2, 2.0, 1.0, 0.1, -0.6, 0.2, 0.9, 0.3, -0.8])
    w = np.exp(logits) / np.exp(logits).sum()
    for j, (i, k) in enumerate(rows):
        yy = y0 - 0.42 * j - 0.2
        ax.add_patch(Rectangle((x0, yy - 0.15), 0.3, 0.3, color=ACC[i], alpha=c))
        ax.text(x0 + 0.45, yy - 0.12, f"cam {i + 1}, alpha = {[-2, -1, 0, 1, 2][k]:+d} deg", color=FG, fontsize=13, alpha=c)
        bw = 3.2 * w[j] / w.max() * seg(u, 0.55, 0.75)
        ax.add_patch(Rectangle((x0 + 4.2, yy - 0.13), bw, 0.26, color=ACC[i], alpha=0.85))
    ax.text(x0 + 4.2, y0 + 0.0, "softmax weight", color=DIM, fontsize=13, alpha=c)
    d = seg(u, 0.72, 0.9)
    ax.text(x0, 3.0, "b_g = sum softmax(l) * z   (masked: only valid samples)", color=FG, fontsize=17, alpha=d)
    ax.text(x0, 2.3, "permutation invariant  -  non-interfering: cams 3 and 4 do not see g and cannot change it",
            color="#5fd38d", fontsize=15, alpha=d)
    ax.text(x0, 1.7, "unseen cell -> learned null token -> the BEV network imagines it from the map prior",
            color=DIM, fontsize=15, alpha=d)


def scene_anchors(ax, u):
    title(ax, "Elevation-angle hypotheses", "road grade and camera-pitch errors look like a constant angular shift")
    x0, y0, s = 1.2, 3.6, 0.16
    ax.plot([x0, x0 + 100 * s], [y0, y0], color=DIM, lw=2)
    cam = (x0, y0 + 1.6 * s * 4)
    ax.add_patch(Circle(cam, 0.15, color=ACC[0], zorder=5))
    ax.text(cam[0] + 0.2, cam[1] + 0.2, "camera", color=FG, fontsize=14)
    ax.text(x0, 0.5, "side view, vertical scale exaggerated x4; hypotheses are straight road profiles of constant grade",
            color=DIM, fontsize=13, alpha=seg(u, 0.05, 0.3))
    a = seg(u, 0.05, 0.35)
    for k, al in enumerate((-2, -1, 0, 1, 2)):
        r = np.linspace(0, 100, 50)
        z = r * math.tan(math.radians(al))
        ax.plot(x0 + r * s, y0 + z * s * 4, color=ACC[k], lw=2, alpha=a)
        ax.text(x0 + 100 * s + 0.15, y0 + 100 * math.tan(math.radians(al)) * s * 4 - 0.1, f"{al:+d} deg", color=ACC[k],
                fontsize=13, alpha=a)
    b = seg(u, 0.35, 0.65)
    for rr in (10, 30, 60, 95):
        for k, al in enumerate((-2, -1, 0, 1, 2)):
            zz = rr * math.tan(math.radians(al))
            ax.add_patch(Circle((x0 + rr * s, y0 + zz * s * 4), 0.07, color=ACC[k], alpha=b, zorder=6))
        ax.text(x0 + rr * s, y0 - 0.45, f"{rr} m", color=DIM, fontsize=12, ha="center", alpha=b)
    c = seg(u, 0.6, 0.85)
    ax.text(W * 0.55, H - 3.2, "angular spacing of hypotheses (from the camera):", color=FG, fontsize=16, alpha=c)
    rngs = np.array([10, 30, 60, 95])
    ang = np.full(4, 1.0)
    met = np.degrees(np.arctan(0.5 / rngs))
    for i, rr in enumerate(rngs):
        yy = H - 4.0 - 0.6 * i
        ax.text(W * 0.55, yy, f"{rr:3d} m", color=DIM, fontsize=14, alpha=c)
        ax.add_patch(Rectangle((W * 0.55 + 1.2, yy - 0.05), 2.5 * ang[i] * c, 0.22, color="#5fd38d"))
        ax.add_patch(Rectangle((W * 0.55 + 5.0, yy - 0.05), 2.5 * met[i] * c, 0.22, color="#ff6b8b"))
    ax.text(W * 0.55 + 1.2, H - 3.65, "elevation angles (1 deg)", color="#5fd38d", fontsize=13, alpha=c)
    ax.text(W * 0.55 + 5.0, H - 3.65, "metric heights (0.5 m)", color="#ff6b8b", fontsize=13, alpha=c)
    ax.text(W * 0.55, 3.2, "uniform pixel spacing at every range: the set pooling picks the\nconsistent slope per cell",
            color=DIM, fontsize=15, alpha=seg(u, 0.8, 0.95))


def scene_jfe(ax, u):
    title(ax, "Jacobian Footprint Encoding", "how many pixels does one metre of road get in this camera?")
    specs = [("wide 120 deg, 960 px", 7.0, ACC[0]), ("tele 30 deg, 768 px", 26.0, ACC[1]),
             ("wide, half resolution", 3.5, ACC[2])]
    for i, (name, ppm, col) in enumerate(specs):
        a = seg(u, 0.1 + 0.15 * i, 0.3 + 0.15 * i)
        x0, y0 = 1.2 + 6.0 * i, 3.0
        ax.add_patch(Rectangle((x0, y0), 5.0, 4.2, fill=False, ec=col, lw=2, alpha=a))
        n = max(2, int(ppm / 2))
        for k in range(n + 1):
            ax.plot([x0 + 0.4 + 4.2 * k / n] * 2, [y0 + 0.6, y0 + 3.6], color=col, lw=0.6, alpha=0.6 * a)
            ax.plot([x0 + 0.4, x0 + 4.6], [y0 + 0.6 + 3.0 * k / n] * 2, color=col, lw=0.6, alpha=0.6 * a)
        ax.text(x0, y0 - 0.6, name, color=FG, fontsize=15, alpha=a)
        ax.text(x0, y0 - 1.15, f"{ppm:.1f} px / m at this cell  ->  log2 = {math.log2(ppm):.2f}", color=col, fontsize=14,
                alpha=a)
    ax.text(1.2, 1.0, "the descriptor carries log2 px/m along x and y, grazing angle, off-axis angle and range: focal "
            "length, resolution,\nlens model and mounting height enter only through these numbers -> fusion weights "
            "behave like inverse variances", color=DIM, fontsize=15, alpha=seg(u, 0.65, 0.85))


def scene_modes(ax, u):
    title(ax, "Mode 2 vs Mode 3", "two ways to turn single-frame maps into a consistent map over time")
    # Mode 2
    a = seg(u, 0.03, 0.2)
    ax.text(1.0, H - 2.8, "Mode 2: learned recurrent Bayes filter", color="#5fd38d", fontsize=20, alpha=a)
    steps = ["warp memory by ego motion", "correlate with new evidence", "correct pose (se(2) + uncertainty)",
             "ConvGRU update -> decode"]
    for i, s in enumerate(steps):
        b = seg(u, 0.1 + 0.08 * i, 0.2 + 0.08 * i)
        ax.add_patch(FancyBboxPatch((1.0, H - 3.75 - 0.82 * i), 7.2, 0.62, boxstyle="round,pad=0.05", color="#1d3326",
                                    alpha=b))
        ax.text(1.25, H - 3.55 - 0.82 * i, f"{i + 1}. {s}", color=FG, fontsize=15, alpha=b)
    # animated BEV: the ego-frame memory scrolls with the motion (warp), fresh evidence enters ahead
    s2, ox2, oy2, top2 = 0.055, 4.6, 0.75, 3.95
    shift = 45.0 * u
    ax.add_patch(Rectangle((1.0, 0.45), 7.2, top2 - 0.3, color="#16261c", alpha=a, zorder=-1))
    draw_bev_road(ax, ox2, oy2, s2, xmax=60, a=0.95 * a, top=top2, shift=shift, xmin=-5)
    ax.add_patch(Wedge((ox2, oy2), 40 * s2, 90 - 55, 90 + 55, color="#ffffff", alpha=0.10 * a, zorder=4))
    car(ax, ox2, oy2, s2 * 1.4, a=a)
    ax.text(1.2, top2 + 0.05, "ego frame: memory warped every frame, new evidence in the camera wedge", color=DIM,
            fontsize=12, alpha=a)
    j = 0.12 * math.sin(u * 40)
    ax.add_patch(FancyArrowPatch((ox2 + 2.2, oy2 + 1.2), (ox2 + 2.2 + j * 6, oy2 + 1.2 + abs(j) * 2),
                                 arrowstyle="-|>", mutation_scale=14, color="#ffb347", alpha=a))
    ax.text(ox2 + 2.4, oy2 + 0.6, "pose correction", color="#ffb347", fontsize=11, alpha=a)
    # Mode 3
    c = seg(u, 0.45, 0.6)
    ax.text(10.4, H - 2.8, "Mode 3: algorithmic world aggregation", color="#4f8cff", fontsize=20, alpha=c)
    st3 = ["rolling world canvas (0.2 m)", "brute-force SE(2) registration", "log-linear pool: softmax(A / W)",
           "= KL barycentre of per-frame maps"]
    for i, s in enumerate(st3):
        b = seg(u, 0.5 + 0.08 * i, 0.6 + 0.08 * i)
        ax.add_patch(FancyBboxPatch((10.4, H - 3.75 - 0.82 * i), 7.6, 0.62, boxstyle="round,pad=0.05", color="#1b2740",
                                    alpha=b))
        ax.text(10.65, H - 3.55 - 0.82 * i, f"{i + 1}. {s}", color=FG, fontsize=15, alpha=b)
    # animated world canvas: the road is fixed, the ego moves, the fused map grows behind it
    s3, ox3, oy3, top3 = 0.055, 14.2, 0.75, 3.95
    pos = 45.0 * seg(u, 0.45, 1.0)
    ax.add_patch(Rectangle((10.4, 0.45), 7.6, top3 - 0.3, color="#151d2e", alpha=c, zorder=-1))
    draw_bev_road(ax, ox3, oy3, s3, xmax=60, a=0.18 * c, top=top3)
    draw_bev_road(ax, ox3, oy3, s3, xmax=min(60, pos + 40), a=0.95 * c, top=top3)
    car(ax, ox3, oy3 + pos * s3, s3 * 1.4, a=c)
    ax.text(10.6, top3 + 0.05, "world frame: each Mode-1 map is registered and pooled into the canvas", color=DIM,
            fontsize=12, alpha=c)


def scene_deploy(ax, u):
    title(ax, "Deployment on Jetson Thor", "calibration is constant per vehicle: fold it into the graph once")
    boxes = ["rig compilation\n(grids, masks, JFE, MLP(gamma))", "ONNX export", "TensorRT FP16 engine", "camera frames -> map"]
    for i, s in enumerate(boxes):
        a = seg(u, 0.05 + 0.12 * i, 0.2 + 0.12 * i)
        ax.add_patch(FancyBboxPatch((1.0 + 4.6 * i, H - 4.6), 3.8, 1.6, boxstyle="round,pad=0.08", color="#2a2440",
                                    alpha=a))
        ax.text(2.9 + 4.6 * i, H - 3.8, s, color=FG, fontsize=15, ha="center", va="center", alpha=a)
        if i:
            ax.add_patch(FancyArrowPatch((0.8 + 4.6 * i, H - 3.8), (1.0 + 4.6 * i, H - 3.8), arrowstyle="-|>",
                                         mutation_scale=18, color=FG, alpha=a))
    lat = None
    try:
        files = sorted((paths.RUNS / "eval" / "latency").glob("*.json"), key=lambda p: p.stat().st_mtime)
        if files:
            lat = json.loads(files[-1].read_text())["results"]
    except Exception:
        lat = None
    b = seg(u, 0.55, 0.8)
    ax.plot([1.0 + 100 * 0.12, 1.0 + 100 * 0.12], [1.2, 4.2], color="#ff6b8b", lw=2, ls="--", alpha=b)
    ax.text(1.0 + 100 * 0.12 + 0.1, 4.0, "100 ms budget", color="#ff6b8b", fontsize=14, alpha=b)
    if lat:
        rows = []
        for n, r in sorted(lat.items(), key=lambda kv: int(kv[0])):
            t = r.get("m1_trt_fp16", {}).get("p50_ms") or r["m1_eager_bf16"]["p50_ms"]
            rows.append((f"Mode 1, {n} cam{'s' if n != '1' else ''}", t))
            rows.append((f"Mode 2, {n} cam{'s' if n != '1' else ''} (eager)", r["m2_eager_bf16"]["p50_ms"]))
        for i, (name, t) in enumerate(rows[:6]):
            yy = 3.7 - 0.5 * i
            ax.add_patch(Rectangle((1.0, yy), min(t, 140) * 0.12 * b, 0.32, color=ACC[i % len(ACC)], alpha=0.9))
            ax.text(1.0 + min(t, 140) * 0.12 * b + 0.15, yy + 0.04, f"{name}: {t:.1f} ms", color=FG, fontsize=13, alpha=b)
    ax.text(1.0, 0.6, "a new vehicle needs a rig compilation and an engine build, never retraining", color=DIM,
            fontsize=15, alpha=seg(u, 0.8, 0.95))


SCENES = [(scene_title, 4.0), (scene_rigs, 7.0), (scene_gsl, 9.0), (scene_anchors, 7.0), (scene_jfe, 6.0),
          (scene_modes, 8.0), (scene_deploy, 6.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", default=str(paths.MEDIA / "explainer" / "tanitmap_explainer.mp4"))
    ap.add_argument("--scene", type=int, default=0, help="render only scene N (1-based)")
    a = ap.parse_args()
    import imageio_ffmpeg

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(W, H), dpi=100, facecolor=BG)
    wr = imageio_ffmpeg.write_frames(str(out), (1920, 1080), fps=a.fps, codec="libx264", pix_fmt_out="yuv420p", macro_block_size=1,
                                     output_params=["-crf", "18", "-preset", "medium", "-movflags", "+faststart"])
    wr.send(None)
    scenes = SCENES if not a.scene else [SCENES[a.scene - 1]]
    n = 0
    for fn, dur in scenes:
        nf = int(dur * a.fps)
        for i in range(nf):
            fig.clf()
            ax = new_ax(fig)
            fn(ax, i / max(1, nf - 1))
            fade = min(1.0, i / 8, (nf - 1 - i) / 8)
            if fade < 1:
                ax.add_patch(Rectangle((0, 0), W, H, color=BG, alpha=1 - fade, zorder=50))
            fig.canvas.draw()
            img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
            wr.send(np.ascontiguousarray(img).tobytes())
            n += 1
    wr.close()
    print("wrote", out, n, "frames", flush=True)


if __name__ == "__main__":
    main()
