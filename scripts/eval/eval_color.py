#!/usr/bin/env python
"""Road-surface colour evaluation (TanitBench colour track).

  python scripts/eval/eval_color.py --ckpt runs/color_v3/ckpt_best.pt --name color_v3 [--frame-stride 5] [--panels 8]
                                    [--post gate+2,paint,detail9]   (inference-time sharpening rules, scored too)

Variants (same frames, same targets):
  nominal       the recorded front camera
  cams3_split   three virtual pinhole cameras re-rendered from the front camera (agnosticism)
  real_3        the recorded front + cross-left + cross-right cameras (clips where all three exist, |dt| <= 20 ms)
Each is scored against the de-occluded colour targets with tanitmap.eval.color (seen / occluded / unseen cells,
by range) and compared with the classic real map (current frame projected onto the ground, gaps = mean colour).
Road-paint contrast (tanitmap.eval.color.MarkingContrast) measures blur.
Writes runs/eval/color/<name>/results.json and private visual panels to media/color/<name>/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap import paths  # noqa: E402
from tanitmap.data import corpus  # noqa: E402
from tanitmap.data.batch import prepare_eval_rig  # noqa: E402
from tanitmap.data.egomask import ego_mask  # noqa: E402
from tanitmap.data.colormap import ColorMosaic, has_colormap, target_weight  # noqa: E402
from tanitmap.data.datasets import ColorFrameDataset, MultiCamFrameDataset, available, available_multicam  # noqa: E402
from tanitmap.eval.color import ColorAccumulator, MarkingContrast, naive_realmap  # noqa: E402
from tanitmap.eval.metrics import SegAccumulator, upsample_to_fine  # noqa: E402
from tanitmap.eval.runner import load_checkpoint  # noqa: E402
from tanitmap.models.color import POST_MODES, crop_gt01, post_rgb  # noqa: E402
from tanitmap.models.mapper import crop_gt  # noqa: E402

CAMS3 = [corpus.FRONT, "camera_cross_left_120fov", "camera_cross_right_120fov"]
VIRT3 = {"model": "pinhole", "hfov": 60, "width": 640, "yaws": [42.0, 0.0, -42.0]}


class ColorMultiCam(Dataset):
    """Real multi-camera frames of one clip plus its colour targets."""

    def __init__(self, rec, frames):
        self.mc = MultiCamFrameDataset(rec, CAMS3, frames=frames, dt_cameras=CAMS3, max_dt_ms=20.0)
        self.mo = ColorMosaic(rec.sha12)
        self.rec = rec

    def __len__(self):
        return len(self.mc)

    def __getitem__(self, i):
        s = self.mc[i]
        rgb, conf, dmax = self.mo.window(s["pose"].numpy())
        s["rgb_t"] = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
        s["rgb_w"] = torch.from_numpy(target_weight(conf, dmax, s["codes"].numpy()))
        ego = np.zeros((s["img"].shape[0], *s["img"].shape[-2:]), np.uint8)      # ego body: front camera only
        ego[CAMS3.index(corpus.FRONT)] = ego_mask(self.rec, tuple(s["img"].shape[-2:]))
        s["ego"] = torch.from_numpy(ego)
        return s


def disp(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x[::-1, ::-1])          # GT raster -> driver view (forward up, left on the left)


def to_u8(t: torch.Tensor) -> np.ndarray:
    return (t.float().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()


def panel(x, b, out, i, path: Path):
    img = to_u8(x["images"][i, 0])
    obs = crop_gt01(out["obs"])[i]
    naive = to_u8(naive_realmap(obs[None])[0])
    pred = to_u8(crop_gt01(out["rgb"])[i])
    tgt = b["rgb_t"][i].permute(1, 2, 0).numpy().copy()
    w = b["rgb_w"][i].numpy()
    tgt[w == 0] = (40, 40, 40)
    gate = (crop_gt01(out["gate"])[i, 0].float().clamp(0, 1) * 255).byte().cpu().numpy()
    gate = cv2.cvtColor(gate, cv2.COLOR_GRAY2RGB)
    if "road" in out:                           # head 2: colour on the predicted paved road only
        off = crop_gt01(out["road"])[i, 0].float().cpu().numpy() < 0.5
        pred[off] = (40, 40, 40)
        gate[off] = (40, 40, 40)
    maps = [disp(a) for a in (naive, pred, tgt, gate)]
    row = np.concatenate(maps, 1)
    s = row.shape[1] / img.shape[1]
    img = cv2.resize(img, (row.shape[1], int(img.shape[0] * s)))
    cv2.imwrite(str(path), np.concatenate([img, row], 0)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])


@torch.no_grad()
def run_variant(model, loader, dev, spec, pdir: Path | None, n_panels: int, posts: tuple = (),
                mask_objects: bool = True) -> dict:
    cm, cb, seg = ColorAccumulator(dev), ColorAccumulator(dev), SegAccumulator(device=dev)
    mc = MarkingContrast(dev)
    cp = {m: ColorAccumulator(dev) for m in posts}
    gsum = gn = 0.0
    road_in = road_w = 0.0
    t_model, frames, made = 0.0, 0, 0
    for b in loader:
        x = prepare_eval_rig(b, dev, spec, (model.cfg.extra or {}).get("prep"))
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x["images"], x["rig"], x["pix_valid"], obs_valid=x["obs_valid"], mask_objects=mask_objects)
        torch.cuda.synchronize()
        t_model += time.time() - t0
        frames += x["images"].shape[0]
        tgt = b["rgb_t"].to(dev).float() / 255
        w = b["rgb_w"].to(dev).float()[:, None] / 255
        # subsets (seen / occluded / unseen) and the real-map baseline come from the plain camera projection, so they
        # are the same with and without object masking; "object" = cells whose camera evidence falls on an object box
        obs = crop_gt01(out.get("obs_unmasked", out["obs"]))
        obj = crop_gt01(out["obj01"]) if "obj01" in out else None
        rgb, naive = crop_gt01(out["rgb"]), naive_realmap(obs)
        cm.add(rgb, tgt, w, obs, obj)
        cb.add(naive, tgt, w, obs, obj)
        for k, im in (("target", tgt), ("model", rgb), ("realmap", naive)):
            mc.add(k, im, w, x["codes"])
        for m in posts:                                 # inference-time sharpening rules, same forward pass
            pr = crop_gt01(post_rgb(out, m))
            cp[m].add(pr, tgt, w, obs, obj)
            mc.add("post:" + m, pr, w, x["codes"])
            del pr
        seg.add(torch.softmax(upsample_to_fine(crop_gt(out["logits"])), 1), x["codes"])
        v = crop_gt01(out["obs"])[:, 3:4]
        gsum += float((crop_gt01(out["gate"]) * v).sum())
        gn += float(v.sum())
        if "road" in out:
            road_in += float((w * (crop_gt01(out["road"]) >= 0.5)).sum())
            road_w += float(w.sum())
        if pdir is not None and made < n_panels:
            panel(x, b, out, 0, pdir / f"panel_{made:02d}.jpg")
            made += 1
    s = seg.summary()
    return {"model": cm.summary(), "baseline_realmap": cb.summary(), "marking_contrast": mc.summary(),
            "post": {m: cp[m].summary() for m in posts},
            "mIoU": s["mIoU"], "frames": frames,
            "gate_mean_seen": gsum / max(gn, 1.0), "model_ms_per_frame": 1000 * t_model / max(frames, 1),
            "target_in_road_mask": road_in / road_w if road_w > 0 else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--frame-stride", type=int, default=5)
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--objmask", default="off", choices=("off", "score", "mask"),
                    help="object masks from the obstacle tracks (scripts/data/build_objmask.py): score = report the "
                         "'object' subset only, mask = also keep object pixels out of the colour observation")
    ap.add_argument("--panels", type=int, default=8)
    ap.add_argument("--variants", default="nominal,cams3_split,real_3")
    ap.add_argument("--post", default="", help="comma list of tanitmap.models.color.post_rgb rules to score as well "
                                                "(e.g. " + ",".join(POST_MODES[1:]) + ")")
    a = ap.parse_args()
    posts = tuple(m for m in a.post.split(",") if m and m != "none")
    dev = "cuda"
    model, kind = load_checkpoint(str(paths.ROOT / a.ckpt), dev)[:2]
    assert getattr(model.cfg, "color", False), "not a colour checkpoint"
    model.eval()
    recs = [r for r in available("eval") if has_colormap(r.sha12)]
    if a.max_clips:
        recs = recs[:a.max_clips]
    frames = None
    res = {"ckpt": a.ckpt, "name": a.name, "clips": len(recs), "frame_stride": a.frame_stride, "variants": {}}
    out_dir = paths.RUNS / "eval" / "color" / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    for v in a.variants.split(","):
        pdir = paths.MEDIA / "color" / a.name / v
        pdir.mkdir(parents=True, exist_ok=True)
        if v in ("nominal", "cams3_split"):
            ds = ColorFrameDataset("eval", recs=recs, random_t=False,
                                   frames=list(range(0, 201, a.frame_stride)), objmask=a.objmask != "off")
            dl = DataLoader(ds, batch_size=4, shuffle=False, num_workers=4)
            r = run_variant(model, dl, dev, None if v == "nominal" else VIRT3, pdir, a.panels, posts,
                            mask_objects=a.objmask == "mask")
            r["clips"] = len(ds.recs)
        else:
            mrecs = [r for r in available_multicam("eval", CAMS3) if has_colormap(r.sha12)]
            if a.max_clips:
                mrecs = mrecs[:a.max_clips]
            if not mrecs:
                continue
            parts = []
            for rec in mrecs:
                ds = ColorMultiCam(rec, list(range(0, rec.T, a.frame_stride)))
                if len(ds):
                    parts.append(ds)
            dl = DataLoader(torch.utils.data.ConcatDataset(parts), batch_size=2, shuffle=False, num_workers=4)
            r = run_variant(model, dl, dev, {"real_cams": CAMS3}, pdir, a.panels, posts)
            r["clips"] = len(parts)
        res["variants"][v] = r
        m, bl = r["model"], r["baseline_realmap"]
        print(f"[{v}] clips {r['clips']} frames {r['frames']}  model L1 {m['all']['L1']:.1f} PSNR {m['all']['PSNR']:.2f}"
              f" | real map L1 {bl['all']['L1']:.1f} PSNR {bl['all']['PSNR']:.2f}"
              f" | occluded {m['occluded']['L1'] or float('nan'):.1f} vs {bl['occluded']['L1'] or float('nan'):.1f}"
              f" | unseen {m['unseen']['L1'] or float('nan'):.1f} vs {bl['unseen']['L1'] or float('nan'):.1f}"
              f" | object {m['object']['L1'] or float('nan'):.1f} vs {bl['object']['L1'] or float('nan'):.1f}"
              f" | mIoU {r['mIoU']:.3f} gate {r['gate_mean_seen']:.2f}"
              f" | paint contrast kept {r['marking_contrast']['model'].get('retention') or float('nan'):.2f}"
              f" (real map {r['marking_contrast']['realmap'].get('retention') or float('nan'):.2f})", flush=True)
        for m in posts:
            pm, rk = r["post"][m], r["marking_contrast"]["post:" + m].get("retention_by_range") or {}
            print(f"    post {m:12s} L1 {pm['all']['L1']:.2f} occluded {pm['occluded']['L1'] or float('nan'):.1f}"
                  f" | paint contrast kept " + " ".join(f"{k} {(x if x is not None else float('nan')):.2f}"
                                                       for k, x in rk.items()), flush=True)
        (out_dir / "results.json").write_text(json.dumps(res, indent=1))
    print("wrote", out_dir / "results.json")


if __name__ == "__main__":
    main()
