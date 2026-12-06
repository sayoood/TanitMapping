"""Data access for the mapping tool: clips, frames, GT, predictions, poses, real-map (ortho) renders, world maps."""
from __future__ import annotations

import json
import threading
import zlib
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .. import paths
from ..data import calib, corpus
from ..data.datasets import GTPACK
from ..data.jpk import JpkReader
from ..geometry.bev import FINE, BevGrid, se2_from_se3
from ..geometry.project import project

CACHE = paths.RUNS / "cache"
_gpu_lock = threading.Lock()


@lru_cache(maxsize=1)
def clip_table() -> dict:
    return {r.sha12: r for r in corpus.load_index()}


def rec(sha12: str) -> corpus.ClipRecord:
    return clip_table()[sha12]


@lru_cache(maxsize=64)
def jpk(sha12: str) -> JpkReader:
    return JpkReader(rec(sha12).frames_path())


@lru_cache(maxsize=64)
def gtk(sha12: str) -> JpkReader:
    return JpkReader(GTPACK / f"{sha12}.gtk")


def has_frames(sha12: str) -> bool:
    return rec(sha12).frames_path().exists()


def frame_jpeg(sha12: str, t: int) -> bytes:
    return jpk(sha12).raw(t)


def codes(sha12: str, t: int) -> np.ndarray:
    g = gtk(sha12)
    h, w = g.header["shape"]
    return np.frombuffer(zlib.decompress(g.raw(t)), np.uint8).reshape(h, w)


def png(a: np.ndarray) -> bytes:
    return cv2.imencode(".png", a)[1].tobytes()


def poses(sha12: str) -> dict:
    g = gtk(sha12)
    P = torch.tensor(g.header["T_world_rig"], dtype=torch.float64)
    T = se2_from_se3(P)
    yaw = torch.atan2(T[:, 1, 0], T[:, 0, 0])
    t_us = g.header["t_img_us"]
    v = [0.0] + [float((P[i, :3, 3] - P[i - 1, :3, 3]).norm() / max(1e-6, (t_us[i] - t_us[i - 1]) / 1e6))
                 for i in range(1, len(t_us))]
    return {"x": T[:, 0, 2].tolist(), "y": T[:, 1, 2].tolist(), "yaw": yaw.tolist(), "t_us": t_us,
            "speed": v, "z": P[:, 2, 3].tolist()}


def clip_meta(sha12: str) -> dict:
    r = rec(sha12)
    g = gtk(sha12) if (GTPACK / f"{sha12}.gtk").exists() else None
    out = {"sha12": r.sha12, "clip_id": r.clip_id, "split": r.split, "rig": r.rig, "T": r.T,
           "has_frames": has_frames(sha12)}
    if g is not None:
        h = np.array(g.header["class_hist"], np.float64).sum(0)
        out["class_share"] = (h / h.sum()).round(4).tolist()
    if out["has_frames"]:
        j = jpk(sha12).header
        out["image"] = {"width": j["width"], "height": j["height"]}
    c = calib.table()[r.clip_id][corpus.FRONT]
    out["camera"] = {"cx": c["cx"], "cy": c["cy"], "fw": c["fw"], "T": c["T"]}
    return out


# ---------------------------------------------------------------------- predictions saved by eval runs
def pred_sources() -> list[dict]:
    """Every eval run that saved per-frame predictions."""
    root = paths.RUNS / "eval"
    out = []
    if not root.exists():
        return out
    for d in sorted(root.glob("*/*/preds")):
        res = d.parent / "results.json"
        meta = json.loads(res.read_text()) if res.exists() else {}
        out.append({"id": f"{d.parent.parent.name}/{d.parent.name}", "suite": d.parent.parent.name,
                    "solution": d.parent.name, "modes": meta.get("modes", []), "ckpt": meta.get("ckpt"),
                    "clips": sorted(p.stem for p in d.glob("*.npz"))})
    return out


@lru_cache(maxsize=16)
def _pred_npz(src_id: str, sha12: str):
    p = paths.RUNS / "eval" / src_id / "preds" / f"{sha12}.npz"
    return dict(np.load(p)) if p.exists() else None


def pred(src_id: str, sha12: str, mode: str, t: int) -> tuple[np.ndarray, np.ndarray] | None:
    z = _pred_npz(src_id, sha12)
    if z is None or f"{mode}_cls" not in z:
        return None
    frames = z["frames"].tolist()
    i = frames.index(t) if t in frames else int(np.argmin(np.abs(np.array(frames) - t)))
    return z[f"{mode}_cls"][i], z[f"{mode}_conf"][i]


def per_frame_iou(src_id: str, sha12: str) -> dict:
    """Per-frame mIoU of every saved mode against the GT (computed on demand, cached)."""
    cp = CACHE / "frame_iou" / src_id.replace("/", "__") / f"{sha12}.json"
    if cp.exists():
        return json.loads(cp.read_text())
    z = _pred_npz(src_id, sha12)
    if z is None:
        return {}
    out = {"frames": z["frames"].tolist()}
    for k in z:
        if not k.endswith("_cls"):
            continue
        m = k[:-4]
        vals = []
        for i, t in enumerate(out["frames"]):
            gt = codes(sha12, t)
            g = cv2.resize(gt, (300, 500), interpolation=cv2.INTER_NEAREST)
            seen = g != 255
            p = z[k][i]
            ious = []
            for c in range(1, 8):
                a, b = (p == c) & seen, (g == c) & seen
                u = (a | b).sum()
                if b.sum() > 50:
                    ious.append((a & b).sum() / max(1, u))
            vals.append(float(np.mean(ious)) if ious else None)
        out[m] = vals
    cp.parent.mkdir(parents=True, exist_ok=True)
    cp.write_text(json.dumps(out))
    return out


# ---------------------------------------------------------------------- real map (ortho) renders
def ego_mask(sha12: str) -> np.ndarray:
    """Automatic ego-body (hood) mask, rig-agnostic: pixels whose intensity barely changes over the clip and that
    connect to the bottom image border.  (H, W) bool, True = ego body.  Cached per clip."""
    cp = CACHE / "egomask" / f"{sha12}.png"
    if cp.exists():
        return cv2.imread(str(cp), cv2.IMREAD_GRAYSCALE) > 127
    J = jpk(sha12)
    n = len(J)
    idx = np.linspace(0, n - 1, min(n, 40)).round().astype(int)
    stack = np.stack([cv2.resize(cv2.cvtColor(J.decode(int(i)), cv2.COLOR_RGB2GRAY), (240, 135),
                                 interpolation=cv2.INTER_AREA).astype(np.float32) for i in idx])
    std = stack.std(0)
    low = (std < 7.0).astype(np.uint8)
    low[: int(135 * 0.55)] = 0                                         # the ego body is in the lower image part
    nlab, lab = cv2.connectedComponents(low)
    keep = set(np.unique(lab[-1][lab[-1] > 0]).tolist())               # components touching the bottom border
    m = np.isin(lab, list(keep)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    m = cv2.resize(m * 255, (J.header["width"], J.header["height"]), interpolation=cv2.INTER_LINEAR)
    cp.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(cp), m)
    return m > 127


def _src_rig(sha12: str, dev="cuda") -> dict:
    s = jpk(sha12).header["scale"]
    c = calib.cam_arrays(rec(sha12).clip_id, corpus.FRONT, s)
    return {k: (torch.as_tensor(v).to(dev).long()[None, None] if k == "kind" else
                torch.as_tensor(v, dtype=torch.float32).to(dev)[None, None]) for k, v in c.items()}


@torch.no_grad()
def ortho_frame(sha12: str, t: int, grid: BevGrid = FINE) -> np.ndarray:
    """RGBA (H, W, 4) uint8 'real map': camera pixels projected onto the ground plane, in the GT raster convention
    (row 0 = nearest x, col 0 = right edge); displays rotate it by 180 degrees like every ego-frame raster."""
    with _gpu_lock:
        rig = _src_rig(sha12)
        img = torch.from_numpy(jpk(sha12).decode(t)).cuda().permute(2, 0, 1)[None].float() / 255
        c = grid.centers("cuda", torch.float32)
        p = torch.cat([c, torch.zeros_like(c[..., :1])], -1).view(1, -1, 3)
        uv, valid, _, _ = project(rig, p)
        H, W = img.shape[-2:]
        g = torch.stack([(uv[..., 0] + 0.5) / W * 2 - 1, (uv[..., 1] + 0.5) / H * 2 - 1], -1).view(1, grid.H, grid.W, 2)
        s = F.grid_sample(img, g, align_corners=False)[0]
        em = torch.from_numpy(ego_mask(sha12)).cuda().float()[None, None]
        a = valid.view(grid.H, grid.W).float() * (F.grid_sample(em, g, align_corners=False)[0, 0] < 0.5).float()
        rgba = torch.cat([s, a[None]], 0).permute(1, 2, 0)          # raw raster convention (like the GT)
        return (rgba * 255).byte().cpu().numpy()


@torch.no_grad()
def world_mosaic(sha12: str, res: float = 0.1, stride: int = 2) -> tuple[np.ndarray, dict]:
    """Real-map mosaic of the whole clip in the world frame: each frame's ground-plane projection blended with
    weight = pixel density^2 (the sharpest observation wins).  Cached as PNG + georef JSON."""
    cdir = CACHE / "mosaic"
    cdir.mkdir(parents=True, exist_ok=True)
    pp, pj = cdir / f"{sha12}.png", cdir / f"{sha12}.json"
    if pp.exists() and pj.exists():
        return cv2.imread(str(pp), cv2.IMREAD_UNCHANGED), json.loads(pj.read_text())
    ps = poses(sha12)
    xs, ys = np.array(ps["x"]), np.array(ps["y"])
    pad = 70.0
    x0, x1, y0, y1 = xs.min() - pad, xs.max() + pad, ys.min() - pad, ys.max() + pad
    Wm, Hm = int((x1 - x0) / res), int((y1 - y0) / res)
    with _gpu_lock:
        rig = _src_rig(sha12)
        em = torch.from_numpy(ego_mask(sha12)).cuda().float()[None, None]
        acc = torch.zeros(3, Hm, Wm, device="cuda")
        wsum = torch.zeros(1, Hm, Wm, device="cuda")
        grid = BevGrid(0.2, 0.0, 60.0, 25.0)
        c = grid.centers("cuda", torch.float32).view(-1, 2)
        p = torch.cat([c, torch.zeros_like(c[:, :1])], -1)[None]
        uv, valid, _, _ = project(rig, p)
        px, _, _, _ = project(rig, p + torch.tensor([0.2, 0, 0], device="cuda"))
        py, _, _, _ = project(rig, p + torch.tensor([0, 0.2, 0], device="cuda"))
        dens = ((px - uv).norm(dim=-1) * (py - uv).norm(dim=-1)).view(-1)
        P = torch.tensor(gtk(sha12).header["T_world_rig"], dtype=torch.float32, device="cuda")
        T2 = se2_from_se3(P)
        J = jpk(sha12)
        for t in range(0, len(J), stride):
            img = torch.from_numpy(J.decode(t)).cuda().permute(2, 0, 1)[None].float() / 255
            H, W = img.shape[-2:]
            g = torch.stack([(uv[..., 0] + 0.5) / W * 2 - 1, (uv[..., 1] + 0.5) / H * 2 - 1], -1).view(1, 1, -1, 2)
            col = F.grid_sample(img, g, align_corners=False)[0, :, 0]                    # (3, P)
            w = (valid.view(-1).float() * dens ** 2) * (F.grid_sample(em, g, align_corners=False).view(-1) < 0.5).float()
            wxy = c @ T2[t, :2, :2].T + T2[t, :2, 2]
            ix = ((wxy[:, 0] - x0) / res).long()
            iy = ((wxy[:, 1] - y0) / res).long()
            ok = (ix >= 0) & (ix < Wm) & (iy >= 0) & (iy < Hm) & (w > 0)
            idx = (iy[ok] * Wm + ix[ok])
            acc.view(3, -1).index_add_(1, idx, col[:, ok] * w[ok])
            wsum.view(1, -1).index_add_(1, idx, w[ok][None])
        rgb = acc / wsum.clamp_min(1e-9)
        a = (wsum > 0).float()
        # fill 1-2 cell holes from the splat with a small dilation
        k = torch.ones(1, 1, 3, 3, device="cuda")
        num = F.conv2d(torch.cat([rgb * a, a])[:, None], k, padding=1)[:, 0]
        filled = num[:3] / num[3:].clamp_min(1e-6)
        rgb = torch.where(a > 0, rgb, filled)
        a = torch.maximum(a, (num[3:] > 0).float())
        out = torch.cat([rgb, a]).flip(1).permute(1, 2, 0)                           # rows: +y up (north-up view)
        out = (out.clamp(0, 1) * 255).byte().cpu().numpy()
    bgra = out[..., [2, 1, 0, 3]]
    cv2.imwrite(str(pp), bgra)
    geo = {"x0": x0, "y0": y0, "res": res, "width": Wm, "height": Hm, "row0": "y = y0 + height*res (top)",
           "note": "pixel (r, c): x = x0 + (c + .5) res, y = y0 + (height - r - .5) res"}
    pj.write_text(json.dumps(geo))
    return bgra, geo


def gt_worldmap(sha12: str) -> tuple[np.ndarray, dict] | None:
    p = paths.CORPUS / "semantic_maps" / "worldmap" / f"{rec(sha12).clip_id}.worldmap.npz"
    if not p.exists():
        return None
    z = np.load(p)
    cls = z["cls"]
    return cls, {"origin": z["origin"].tolist(), "res": float(z["res"]), "shape": list(cls.shape)}
