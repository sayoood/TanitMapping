"""Object masks of the front camera from the corpus obstacle tracks (built by scripts/data/build_objmask.py).

Polygons are stored per clip in source-image pixels (1920 x 1080) and rasterised on load at the size of the frame
pack (scale, crop_top from its header).  1 = object (vehicle, person, rider, ...)."""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from .. import paths
from .obstacles import CLASSES  # noqa: F401  (class index of the stored polygons)

OBJMASK = paths.DATA / "objmask"
VERSION = "om1"


@lru_cache(maxsize=32)
def load(sha12: str) -> dict | None:
    f = OBJMASK / f"{sha12}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return {k: z[k] for k in ("xy", "off", "frame", "cls")}


def has(sha12: str) -> bool:
    return (OBJMASK / f"{sha12}.npz").exists()


def rasterise(d: dict, t: int, size: tuple[int, int], scale: float = 0.5, crop_top: int = 0,
              dilate_px: int = 3) -> np.ndarray:
    """(H, W) uint8 mask of frame t for an image of `size` that is the source image scaled by `scale`, with the
    source rows above `crop_top` (source pixels, band packs) not stored.  Polygons are dilated by dilate_px (box and
    timing tolerance)."""
    H, W = size
    m = np.zeros((H, W), np.uint8)
    if d is None:
        return m
    for p in np.nonzero(d["frame"] == t)[0]:
        q = d["xy"][d["off"][p]:d["off"][p + 1]].astype(np.float64)
        q = (q + 0.5) * scale - 0.5
        q[:, 1] -= crop_top * scale
        cv2.fillPoly(m, [np.round(q * 4).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=2)
    if dilate_px > 0 and m.any():
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1)))
    return m
