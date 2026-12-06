"""Live inference for the UI (Agnostic Lab, on-demand predictions): one frame, any checkpoint, any virtual rig."""
from __future__ import annotations

import json
import time
from functools import lru_cache

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .. import paths
from ..data import corpus
from ..data.batch import prepare_eval_rig
from ..data.datasets import _Clip
from ..eval.runner import load_checkpoint
from ..geometry.bev import FINE
from ..models.mapper import crop_gt
from ..viz.overlay import paint_codes_rig
from .data_api import _gpu_lock, clip_table


@lru_cache(maxsize=2)
def model(ckpt: str):
    return load_checkpoint(ckpt)


def list_checkpoints() -> list[str]:
    """Mapper checkpoints (Mode 1 / Mode 2); map-prior runs have no image path and are left out."""
    out = []
    for p in paths.RUNS.glob("*/ckpt_*.pt"):
        try:
            kind = json.loads((p.parent / "progress.json").read_text()).get("kind", "")
        except Exception:
            kind = ""
        if kind != "train_prior":
            out.append(str(p.relative_to(paths.ROOT)))
    return sorted(out)


@torch.no_grad()
def infer(sha12: str, t: int, ckpt: str, rig_spec: dict | None) -> dict:
    full = paths.ROOT / ckpt
    if not str(full.resolve()).startswith(str(paths.RUNS.resolve())):
        raise ValueError("checkpoint must be under runs/")
    rec = clip_table()[sha12]
    with _gpu_lock:
        m, kind = model(str(full))
        m1 = m.m1 if kind == "m2" else m
        prep = (getattr(m1.cfg, "extra", None) or {}).get("prep")
        src = (prep or {}).get("source", "")
        if src and not rec.frames_path(corpus.FRONT, src).exists():
            src = ""                                   # native pack not fetched: the 960 pack (same scales)
        s = _Clip(rec, source=src).sample(int(t))
        b = torch.utils.data.default_collate([s])
        x = prepare_eval_rig(b, "cuda", rig_spec or None, prep)
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = m1(x["images"], x["rig"], x["pix_valid"])
        torch.cuda.synchronize()
        ms = (time.time() - t0) * 1e3
        prob = torch.softmax(crop_gt(out["logits"]).float(), 1)[0]
        conf, cls = prob.max(0)
        gt = b["codes"][0].numpy()
        g02 = cv2.resize(gt, (300, 500), interpolation=cv2.INTER_NEAREST)
        seen = g02 != 255
        p = cls.cpu().numpy().astype(np.uint8)
        ious = {}
        for c in range(1, 8):
            a, bb = (p == c) & seen, (g02 == c) & seen
            if bb.sum() > 50:
                ious[c] = float((a & bb).sum() / max(1, (a | bb).sum()))
        cams = []
        imgs = x["images"][0]
        painted = paint_codes_rig(imgs, {k: v[:1] for k, v in x["rig"].items()},
                                  torch.from_numpy(_upsample_codes(p)), FINE, alpha=0.45)
        for i in range(imgs.shape[0]):
            raw = (imgs[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)[:, :, ::-1]
            pnt = (painted[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)[:, :, ::-1]
            cams.append({"raw": cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes(),
                         "overlay": cv2.imencode(".jpg", pnt, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()})
        rig = {k: v[0].cpu().tolist() for k, v in x["rig"].items()}
    return {"cls": p, "conf": (conf * 255).byte().cpu().numpy(), "cams": cams, "ms": ms, "iou": ious,
            "mIoU": float(np.mean(list(ious.values()))) if ious else None, "rig": rig, "kind": kind,
            "image_hw": list(x["images"].shape[-2:]), "n_cams": int(x["images"].shape[1])}


def _upsample_codes(p02: np.ndarray) -> np.ndarray:
    return cv2.resize(p02, (600, 1000), interpolation=cv2.INTER_NEAREST)
