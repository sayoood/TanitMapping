#!/usr/bin/env python
"""Rig-randomisation sanity check: render virtual cameras and paint the GT through each VIRTUAL calibration.
If the geometry is right, painted lane lines sit on the rendered lines in every virtual view.
Also checks project/unproject round trips for all camera models.   Writes media/checks/virtual_*.jpg
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap import paths  # noqa: E402
from tanitmap.data.batch import AugConfig, prepare  # noqa: E402
from tanitmap.data.datasets import FrameDataset, available  # noqa: E402
from tanitmap.geometry.bev import FINE  # noqa: E402
from tanitmap.geometry.project import project, unproject  # noqa: E402
from tanitmap.viz.overlay import paint_codes_rig  # noqa: E402


def roundtrip(rig):
    B, N = rig["T"].shape[:2]
    W, H = rig["size"][0, 0].tolist()
    uv = torch.stack(torch.meshgrid(torch.linspace(5, W - 5, 20), torch.linspace(5, H - 5, 12), indexing="xy"), -1)
    uv = uv.reshape(1, 1, -1, 2).expand(B, N, -1, -1).to(rig["T"].device)
    ray = unproject(rig, uv)
    p = torch.einsum("bnij,bnpj->bnpi", rig["T"][..., :3, :3], ray * 10.0) + rig["T"][..., None, :3, 3]
    uv2, ok, _, _ = project(rig, p)
    err = (uv2 - uv).norm(dim=-1)[ok]
    return float(err.max()) if err.numel() else -1.0, float(ok.float().mean())


def main():
    dev = "cuda"
    recs = available("eval")[:4]
    ds = FrameDataset("eval", recs=recs, random_t=False, frames=[60])
    b = torch.utils.data.default_collate([ds[i] for i in range(len(ds))])
    out = paths.MEDIA / "checks"
    out.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(1)
    for trial, (pv, nv) in enumerate([(1.0, (1, 0, 0)), (1.0, (0, 1, 0)), (1.0, (0, 0, 1)), (0.0, (1, 0, 0))]):
        x = prepare(b, dev, train=True, aug=AugConfig(p_virtual=pv, nv_probs=nv, p_mirror=0.5, photometric=False), gen=gen)
        print("trial", trial, "virtual", x["virtual"], "images", tuple(x["images"].shape), "roundtrip px err/valid",
              roundtrip(x["rig"]))
        rows = []
        for i in range(x["images"].shape[0]):
            rig_i = {k: v[i:i + 1] for k, v in x["rig"].items()}
            painted = paint_codes_rig(x["images"][i], rig_i, x["codes"][i], FINE, alpha=0.45)
            if x["pix_valid"] is not None:
                painted = painted * (0.35 + 0.65 * x["pix_valid"][i])
            row = torch.cat(list(painted), -1)
            rows.append(row)
        wmax = max(r.shape[-1] for r in rows)
        rows = [torch.nn.functional.pad(r, (0, wmax - r.shape[-1])) for r in rows]
        mosaic = (torch.cat(rows, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        cv2.imwrite(str(out / f"virtual_{trial}.jpg"), mosaic[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("ok", out)


if __name__ == "__main__":
    with torch.no_grad():
        main()
