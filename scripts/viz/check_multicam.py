#!/usr/bin/env python
"""Calibration check for the surround cameras: paint the (front-derived) GT map into every available camera.

  python scripts/viz/check_multicam.py [sha12] [t]

If the extrinsics/intrinsics of a side camera were wrong, lane lines and road edges painted from the GT would
not land on the markings in that camera.  Writes media/checks/multicam_<sha12>_<t>.jpg (private imagery) and
prints the per-camera fraction of painted pixels and the frame-time offset to the label.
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
from tanitmap.data.datasets import MultiCamFrameDataset, available  # noqa: E402
from tanitmap.geometry.bev import FINE  # noqa: E402
from tanitmap.viz.overlay import paint_codes_rig  # noqa: E402


def main():
    cams_all = corpus.CAMERAS_PAI
    recs = available("eval")
    have = lambda r: [c for c in cams_all if r.frames_path(c).exists()]
    if len(sys.argv) > 1:
        rec = corpus.get(sys.argv[1])
    else:
        rec = max(recs, key=lambda r: len(have(r)))
    cams = have(rec)
    t = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    ds = MultiCamFrameDataset(rec, cams, [t], dt_cameras=cams, max_dt_ms=1e9)
    s = ds[0]
    img = s["img"].float().cuda() / 255.0                                          # (N, 3, H, W)
    rig = {k[4:]: v[None].cuda() for k, v in s.items() if k.startswith("cam_")}
    rig = {k: (v.long() if k == "kind" else v.float()) for k, v in rig.items()}
    painted = paint_codes_rig(img, rig, torch.from_numpy(s["codes"].numpy() if hasattr(s["codes"], "numpy")
                                                         else s["codes"]), FINE, alpha=0.55)
    tiles = []
    for i, c in enumerate(cams):
        a = (painted[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        a = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
        a = cv2.resize(a, (640, 360))
        frac = float(((painted[i] - img[i]).abs().sum(0) > 1e-3).float().mean())
        dt = ds.clips[c].img.header.get("dt_to_gt_us", [0] * rec.T)[t] / 1e3
        cv2.putText(a, f"{c}  dt {dt:+.1f} ms  painted {100 * frac:.1f}%", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        print(c, f"dt={dt:+.1f}ms painted={100 * frac:.1f}%")
        tiles.append(a)
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[i:i + 3], 1) for i in range(0, len(tiles), 3)]
    out = paths.MEDIA / "checks" / f"multicam_{rec.sha12}_{t}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("wrote", out)


if __name__ == "__main__":
    main()
