"""Road-surface colour targets: per-clip world-frame colour mosaics (built by scripts/data/build_colormap.py)
and their view in the ego window of one frame.

Files per clip in data/colormap/:
  <sha12>.jpg       RGB mosaic (JPEG q95), 0.1 m cells, de-occluded road-surface colour
  <sha12>.aux.png   uint8 x 3: confidence (0..255), best footprint density (16 * (log2 px/cell + 4)), observations
  <sha12>.json      georeference: mosaic pixel (r, c) has mosaic coords (u0 + (c + .5) res, v0 + (r + .5) res);
                    world = R(theta) (u, v)
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import cv2
import numpy as np

from .. import paths
from ..geometry.bev import FINE, ROAD_SURFACE, BevGrid

# TANIT_COLORMAP: read another target set (e.g. data/colormap_cm4 while it is built next to the current one)
COLORMAP = Path(os.environ["TANIT_COLORMAP"]) if os.environ.get("TANIT_COLORMAP") else paths.DATA / "colormap"


def has_colormap(sha12: str) -> bool:
    return (COLORMAP / f"{sha12}.json").exists()


def _grid_xy(grid: BevGrid) -> tuple[np.ndarray, np.ndarray]:
    xs = grid.x_min + (np.arange(grid.H, dtype=np.float64) + 0.5) * grid.res
    ys = -grid.y_half + (np.arange(grid.W, dtype=np.float64) + 0.5) * grid.res
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    return X, Y


_GRID_CACHE: dict = {}


class ColorMosaic:
    def __init__(self, sha12: str):
        self.sha12 = sha12
        self.geo = json.loads((COLORMAP / f"{sha12}.json").read_text())
        self._rgb = None
        self._aux = None

    def load(self):
        if self._rgb is None:
            bgr = cv2.imread(str(COLORMAP / f"{self.sha12}.jpg"), cv2.IMREAD_COLOR)
            self._rgb = np.ascontiguousarray(bgr[:, :, ::-1])
            self._aux = cv2.imread(str(COLORMAP / f"{self.sha12}.aux.png"), cv2.IMREAD_UNCHANGED)
        return self._rgb, self._aux

    def window(self, T_world_rig: np.ndarray, grid: BevGrid = FINE):
        """Ego-window view of the mosaic at a frame pose (4x4 or 3x3 SE(2)).
        Returns rgb (H, W, 3) uint8, conf (H, W) uint8 and the best footprint density dmax (H, W) float32
        (image px^2 per 0.1 m cell) in the GT raster convention (row 0 nearest, col 0 right).
        Cells outside the mosaic get conf 0."""
        rgb, aux = self.load()
        if grid not in _GRID_CACHE:
            _GRID_CACHE[grid] = _grid_xy(grid)
        X, Y = _GRID_CACHE[grid]
        T = np.asarray(T_world_rig, np.float64)
        yaw = math.atan2(T[1, 0], T[0, 0])
        tx, ty = (T[0, 3], T[1, 3]) if T.shape == (4, 4) else (T[0, 2], T[1, 2])
        c, s = math.cos(yaw), math.sin(yaw)
        Xw, Yw = c * X - s * Y + tx, s * X + c * Y + ty
        g = self.geo
        ct, st = math.cos(g["theta"]), math.sin(g["theta"])
        u, v = ct * Xw + st * Yw, -st * Xw + ct * Yw
        mc = ((u - g["u0"]) / g["res"] - 0.5).astype(np.float32)
        mr = ((v - g["v0"]) / g["res"] - 0.5).astype(np.float32)
        out = cv2.remap(rgb, mc, mr, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        conf = cv2.remap(np.ascontiguousarray(aux[..., 0]), mc, mr, cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        dq = cv2.remap(np.ascontiguousarray(aux[..., 1]), mc, mr, cv2.INTER_NEAREST,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        dmax = np.exp2(dq.astype(np.float32) / 16 - 4) * (dq > 0)
        return out, conf, dmax


def ego_road(codes: np.ndarray, seed_m: float = 25.0, seed_half_m: float = 2.0, res: float = 0.1,
             through_unseen: bool = False) -> np.ndarray:
    """(H, W) bool: paved road cells (ROAD_SURFACE) 4-connected to the road straight ahead of the car (rows up to
    seed_m, |y| <= seed_half_m), in the GT raster convention (row 0 nearest, centre column y = 0).
    Road beyond a barrier or a verge (the other carriageway, a slip road, a parallel street) is labelled road too,
    but the camera sees it only past the barrier, the verge and its vegetation: its ground-plane projection is a
    smear.  through_unseen lets not-seen cells (255) connect road components (they are never kept themselves)."""
    road = np.isin(codes, ROAD_SURFACE)
    link = (road | (codes == 255)) if through_unseen else road
    n, lab = cv2.connectedComponents(link.astype(np.uint8), connectivity=4)
    H, W = codes.shape
    r1, c0, c1 = int(seed_m / res), W // 2 - int(seed_half_m / res), W // 2 + int(seed_half_m / res)
    seed = lab[:r1, c0:c1][road[:r1, c0:c1]]
    keep = np.unique(seed[seed > 0])
    if keep.size == 0:
        return np.zeros_like(road)
    return road & np.isin(lab, keep)


def target_weight(conf: np.ndarray, dmax: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Training/evaluation weight of a colour target cell, uint8 0..255:
    confidence x sharpness of the best view (1 at >= 1 image px per cell, sqrt below) x paved road surface
    connected to the car's own road (ego_road; ROAD_SURFACE: drivable, lane line, crosswalk, arrow/text, hatched).
    Not class 0 'seen, no map class' (buildings, vegetation, objects), 5 (kerbs, barriers) or 7 (sidewalk / verge,
    mostly grass beside rural roads): their ground-plane projection is not their colour."""
    sharp = np.sqrt(np.clip(dmax, 0.0, 1.0))
    return np.round(conf.astype(np.float32) * sharp * ego_road(codes)).astype(np.uint8)
