#!/usr/bin/env python
"""Calibration sanity check: paint the GT BEV map into the front camera (flat ground z=0 in the rig frame).

  python scripts/viz/check_projection.py <clip_id|sha12> [frame ...]
Writes media/checks/proj_<sha12>_<t>.jpg  (private: contains dataset imagery).
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap import paths  # noqa: E402
from tanitmap.data import corpus  # noqa: E402
from tanitmap.data.jpk import JpkReader  # noqa: E402
from tanitmap.geometry.bev import FINE, colorize  # noqa: E402
from tanitmap.geometry.rig import camera_for_clip  # noqa: E402
from tanitmap.viz.overlay import paint_codes  # noqa: E402


def main():
    rec = corpus.get(sys.argv[1])
    ts = [int(t) for t in sys.argv[2:]] or [20, 100, 180]
    g = corpus.load_gt(rec)
    jr = JpkReader(rec.frames_path())
    cam = camera_for_clip(rec.clip_id, corpus.FRONT).scaled(jr.header["scale"]).to("cuda")
    out = paths.MEDIA / "checks"
    out.mkdir(parents=True, exist_ok=True)
    for t in ts:
        img = jr.decode(t)
        painted = paint_codes(img, cam, g["fine_codes"][t], FINE, alpha=0.5)
        bev = colorize(g["fine_codes"][t])
        bev = cv2.resize(bev, (painted.shape[0] * 600 // 1000, painted.shape[0]), interpolation=cv2.INTER_NEAREST)
        canvas = np.concatenate([painted, bev], 1)
        p = out / f"proj_{rec.sha12}_{t:03d}.jpg"
        cv2.imwrite(str(p), canvas[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(p)


if __name__ == "__main__":
    with torch.no_grad():
        main()
