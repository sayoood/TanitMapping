"""Ego-body (hood) masks of the recorded front camera.

The ego body is rigid with the camera.  Its outline is the same in every frame of a clip and, for one mounting
family (rig), nearly the same in every clip.  Per-clip temporal statistics alone fail in two cases:
- at night, where reflections move over the hood;
- when the ego stands still, so that the road is as static as the hood.

The rig outline is therefore estimated from many clips.  The hood outline is the one contour that stays sharp
in the temporal mean image of every clip, while scene edges blur out during driving.  It is found as the best
smooth, full-width path, by dynamic programming, through the median over clips of the mean images' gradient
magnitude.  A second pass accepts a strong persistent edge above that path where one exists: a reflective hood
whose bright top is part of the body.

The clip mask is the rig mask, grown by a safety margin.  A clip-specific refinement by temporal variance was
tried and rejected: low-texture asphalt just in front of the vehicle is as static as the body while driving,
so it masked road.  Rare vehicle variants with a body part above the rig
outline are handled downstream: the colour-map builder caps the footprint-density weight, so the few views
from right in front of the vehicle cannot dominate a cell (scripts/data/build_colormap.py).

Over-masking costs little: a ground cell next to the vehicle was seen from further away a few frames earlier.
Under-masking paints the hood into every map cell it passes over.
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np

from .. import paths
from .corpus import ClipRecord
from .jpk import JpkReader

SW, SH = 240, 135          # statistics resolution
LO = 0.55                  # the ego body lies below 0.55 H
N_FRAMES = 40              # frames per clip for the temporal statistics
N_CLIPS = 80               # clips per rig for the rig outline
MARGIN = 2                 # safety margin in rows at SH (1.5 % of the image height)
STD_LOW = 7.0              # temporal std (grey levels) of a static pixel (fallback without a rig outline)
MIN_STRENGTH = 2.5         # outline edge strength / median edge strength; below: no visible ego body
VERSION = 2

STATS = paths.CACHE / "egomask" / "stats"
RIGS = paths.DATA / "egomask"


def clip_stats(rec: ClipRecord) -> tuple[np.ndarray, np.ndarray]:
    """Temporal mean and std of the grey image at (SH, SW) over up to N_FRAMES evenly spaced frames (cached)."""
    p = STATS / f"{rec.sha12}.npz"
    if p.exists():
        d = np.load(p)
        return d["mean"], d["std"]
    J = JpkReader(rec.frames_path())
    n = len(J)
    idx = np.linspace(0, n - 1, min(n, N_FRAMES)).round().astype(int)
    st = np.stack([cv2.resize(cv2.cvtColor(J.decode(int(i)), cv2.COLOR_RGB2GRAY), (SW, SH),
                              interpolation=cv2.INTER_AREA).astype(np.float32) for i in idx])
    mean, std = st.mean(0), st.std(0)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, mean=mean.astype(np.float16), std=std.astype(np.float16))
    os.replace(tmp, p)
    return mean, std


def _grad(m: np.ndarray, lo: int) -> np.ndarray:
    b = m[lo:].astype(np.float32)
    b = (b - b.mean()) / (b.std() + 1e-3)
    return np.hypot(cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3))


def _dp(S: np.ndarray, allowed: np.ndarray | None = None, beta: float = 0.15) -> np.ndarray:
    """Maximum-score path from left to right, one row per column, |step| <= 1 row; higher rows get a small bonus."""
    h, W = S.shape
    S = S / (np.quantile(S, 0.95) + 1e-6) + beta * (1 - np.arange(h)[:, None] / max(h - 1, 1))
    if allowed is not None:
        S = np.where(allowed, S, -1e3)
    acc = S[:, 0].copy()
    back = np.zeros((h, W), np.int8)
    for c in range(1, W):
        cand = np.stack([np.r_[-1e9, acc[:-1]], acc, np.r_[acc[1:], -1e9]])
        k = cand.argmax(0)
        acc = cand[k, np.arange(h)] + S[:, c]
        back[:, c] = k - 1
    r = np.zeros(W, int)
    r[-1] = int(acc.argmax())
    for c in range(W - 1, 0, -1):
        r[c - 1] = r[c] + back[r[c], c]
    return r


def outline_from_means(means: np.ndarray) -> dict:
    """Rig outline from per-clip temporal mean images (n, SH, SW): top ego row per column (full SH rows) or None."""
    lo = int(SH * LO)
    MG = cv2.GaussianBlur(np.median(np.stack([_grad(m, lo) for m in means]), 0), (3, 3), 0)
    h = MG.shape[0]
    cols = np.arange(SW)
    c1 = _dp(MG[2:-1]) + 2
    s1 = MG[c1, cols]
    strength = float(s1.mean() / (np.median(MG) + 1e-6))
    if strength < MIN_STRENGTH:
        return {"rows": None, "strength": strength, "accepted_upper": 0}
    # second pass: a strong persistent edge up to 25 rows above the path (bright top of a reflective hood)
    rows = np.arange(h)[:, None]
    allowed = (rows <= c1[None] - 3) & (rows >= c1[None] - 25)
    top = c1.copy()
    acc = np.zeros(SW, bool)
    if allowed.any():
        c2 = _dp(MG, allowed)
        k = np.ones(9) / 9
        sm = lambda v: np.convolve(np.pad(v, 4, mode="edge"), k, mode="valid")  # noqa: E731
        ok = allowed[np.clip(c2, 0, h - 1), cols]
        acc = ok & (sm(MG[np.clip(c2, 0, h - 1), cols]) >= 0.5 * sm(s1))
        # keep only accepted runs of >= 12 columns (a body edge, not a stray texture)
        n, lab = cv2.connectedComponents(acc.astype(np.uint8)[None])
        for i in range(1, n):
            if (lab[0] == i).sum() < 12:
                acc[lab[0] == i] = False
        top = np.where(acc, c2, c1)
    return {"rows": (top + lo).astype(int).tolist(), "strength": strength, "accepted_upper": int(acc.sum())}


def rig_outline(rig: str, recs: list[ClipRecord]) -> dict:
    """Outline of rig `rig`, estimated once from up to N_CLIPS of its clips (deterministic sample) and cached."""
    p = RIGS / f"rig_{rig}.json"
    if p.exists():
        d = json.loads(p.read_text())
        if d.get("version") == VERSION:
            return d
    rr = sorted((r for r in recs if r.rig == rig and r.frames_path().exists()), key=lambda r: r.sha12)
    if not rr:
        return {"rows": None, "strength": 0.0, "n_clips": 0, "version": VERSION}
    pick = [rr[i] for i in np.linspace(0, len(rr) - 1, min(len(rr), N_CLIPS)).round().astype(int)]
    means = np.stack([clip_stats(r)[0].astype(np.float32) for r in pick])
    d = outline_from_means(means)
    d.update(rig=rig, n_clips=len(pick), version=VERSION, stats_size=[SH, SW])
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(d))
    os.replace(tmp, p)
    return d


def _clip_only(std: np.ndarray) -> np.ndarray:
    """Fallback without a rig outline: the clip's static region connected to the bottom border (lower 45 %)."""
    low = (std < STD_LOW).astype(np.uint8)
    low[: int(SH * LO)] = 0
    _, lab = cv2.connectedComponents(low)
    keep = np.unique(lab[-1][lab[-1] > 0])
    return np.isin(lab, keep)


def clip_mask(rec: ClipRecord, recs: list[ClipRecord], size: tuple[int, int]) -> np.ndarray:
    """(H, W) bool ego-body mask of clip `rec` at image size (H, W).  recs: clips to estimate its rig outline."""
    ol = rig_outline(rec.rig, recs)["rows"]
    if ol is None:
        m = _clip_only(clip_stats(rec)[1].astype(np.float32))
    else:
        m = np.arange(SH)[:, None] >= (np.asarray(ol) - MARGIN)[None]
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    H, W = size
    return cv2.resize(m * 255, (W, H), interpolation=cv2.INTER_LINEAR) > 127


def ego_mask(rec: ClipRecord, size: tuple[int, int], recs: list[ClipRecord] | None = None) -> np.ndarray:
    """Cached clip_mask (runs/cache/egomask2/<sha12>.png, written atomically: data-loader workers share it)."""
    p = paths.RUNS / "cache" / "egomask2" / f"{rec.sha12}.png"
    if p.exists():
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if m is not None and m.shape == tuple(size):
            return m > 127
    if recs is None:
        from .corpus import load_index
        recs = load_index()
    m = clip_mask(rec, recs, size)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{rec.sha12}.{os.getpid()}.tmp.png")
    cv2.imwrite(str(tmp), m.astype(np.uint8) * 255)
    os.replace(tmp, p)
    return m
