#!/usr/bin/env python
"""Stage 1c: road-surface colour map.  Mode 1 learns, next to the semantic map, the true colour of every 0.1 m
cell: road pixels kept, vehicles and other objects removed, gaps filled.

  python scripts/train/train_color.py --run color_v3 --init runs/m1_v1/ckpt_best.pt --steps 12000 [--head 2]
  python scripts/train/train_color.py --run color_v4 --init runs/color_v3/ckpt_best.pt --head 3   (v4: from v3)

Starts from a trained Mode-1 checkpoint and adds the colour head (tanitmap/models/color.py).  Targets are the
de-occluded clip mosaics of scripts/data/build_colormap.py, restricted to paved road cells (ROAD_SURFACE) connected
to the car's own road (tanitmap.data.colormap.ego_road).  Road paint (lane lines, crosswalks, arrows) weighs
--w-mark times more in the colour loss: it is a few per cent of the cells, and color_v2 blurred it away.
Head 2 (default) adds two direct losses next to the colour loss:
  gate     balanced BCE on the copy gate: copy where the relit camera pixel matches the target, fill in where
           something else covers the road (vehicles, people, shadows, the smear of anything above the road).
           The match is taken over shifts of up to --gate-shift cells: paint edges then do not read as
           mismatches, which taught color_v2 to fill in (blur) lane lines it could have copied.
  relight  Cauchy loss of the relit camera pixel obs * exp(k) against the target, on every seen target cell, so the
           gain field learns the headlight pattern and exposure even where the gate still fills in.
Head 3 (color_v4) relights with the gain of the plain road around each cell and copies guarded road paint
(tanitmap/models/color.py, ColorHead2 docstring); beyond --far-m the gate match tolerates --gate-shift-far cells
(the ground-plane projection error grows with range).
The semantic loss is kept, so the semantic map is not forgotten.  Rig randomisation as in Mode 1; photometric
jitter is applied identically to the images and the colour target (the target is the colour as this camera sees
it), and only per sample, not per camera.
Model selection: colour L1 on the held-out train clips; the semantic mIoU there is logged alongside.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap import paths  # noqa: E402
from tanitmap.data.batch import AugConfig, prepare  # noqa: E402
from tanitmap.data.datasets import ColorFrameDataset, available, train_val_split  # noqa: E402
from tanitmap.eval.color import ColorAccumulator, MarkingContrast, naive_realmap, paint_mask  # noqa: E402
from tanitmap.eval.metrics import SegAccumulator, upsample_to_fine  # noqa: E402
from tanitmap.models.color import crop_gt01  # noqa: E402
from tanitmap.models.mapper import Mapper, MapperConfig, crop_gt  # noqa: E402
from tanitmap.train.common import EMA, RunDir, cosine_lr  # noqa: E402
from tanitmap.train.losses import map_loss  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_m1 import class_weights  # noqa: E402


def color_targets(b: dict, x: dict, dev) -> tuple[torch.Tensor, torch.Tensor]:
    tgt = b["rgb_t"].to(dev, non_blocking=True).float() / 255                       # (B, 3, 1000, 600)
    w = b["rgb_w"].to(dev, non_blocking=True).float()[:, None] / 255               # (B, 1, 1000, 600)
    m = x["mirrored"].view(-1, 1, 1, 1)
    return torch.where(m, tgt.flip(-1), tgt), torch.where(m, w.flip(-1), w)


def photometric_shared(images: torch.Tensor, tgt: torch.Tensor, gen: torch.Generator, p: float = 0.8):
    """Same colour transform for all cameras of a sample and for its colour target; noise and blur on images only."""
    B = images.shape[0]
    dev = images.device

    def U(lo, hi):
        return (torch.rand(B, generator=gen) * (hi - lo) + lo).to(dev)

    on = (torch.rand(B, generator=gen) < p).to(dev).float()
    gain = 1 + on * (U(0.7, 1.3) - 1)
    con = 1 + on * (U(0.75, 1.25) - 1)
    sat = 1 + on * (U(0.6, 1.3) - 1)
    wb = on * U(-0.06, 0.06)
    gam = 1 + on * (U(0.8, 1.25) - 1)
    mean = images.mean(dim=(1, 2, 3, 4)) * gain                                     # contrast pivot of the sample
    wbv = torch.tensor([1.0, 0.0, -1.0], device=dev)

    def tf(x, shape):
        v = lambda a: a.view(*shape)
        x = x * v(gain)
        x = (x - v(mean)) * v(con) + v(mean)
        g = x.mean(-3, keepdim=True)
        x = (x - g) * v(sat) + g
        wshape = [1] * len(shape)
        wshape[-3] = 3
        x = x * (1 + v(wb) * wbv.view(*wshape))                                    # white balance
        return x.clamp(0, 1) ** v(gam)

    img = tf(images, (B, 1, 1, 1, 1))
    noise = (torch.rand(B, generator=gen).to(dev) < 0.25).float() * U(0, 0.03) * on
    img = (img + torch.randn_like(img) * noise.view(B, 1, 1, 1, 1)).clamp(0, 1)
    return img, tf(tgt, (B, 1, 1, 1)).clamp(0, 1)


def paste_occluders(images: torch.Tensor, gen: torch.Generator, p: float = 0.5, n_max: int = 3,
                    valid: torch.Tensor | None = None) -> torch.Tensor:
    """Synthetic occluders (colour v4): with probability p per sample, paste 1..n_max boxes into a camera image, each
    with its bottom edge on the road: a crop of another image of the batch (vehicles, buildings, vegetation) or a
    shaded flat colour (a car body), half of them with a darker band below (its shadow).  The colour target is not
    changed, so under a box the copy gate must close and the generated colour must reproduce the road.  Without it
    the generated colour learned to reproduce what the camera shows: under real vehicles it was barely better than
    copying the vehicle (the smears in the colour videos).  valid (B, N, 1, H, W): pixels that may be observed (not
    the ego body, inside a virtual camera's source image); a box stands on the lowest valid row or above it."""
    B, N, _, H, W = images.shape
    out = images.clone()
    dev, dt = images.device, images.dtype
    r = lambda: float(torch.rand(1, generator=gen))
    ramp = torch.linspace(1.0, 0.55, H, device=dev, dtype=dt).view(1, H, 1)
    for b in range(B):
        if r() > p:
            continue
        for _ in range(1 + int(r() * n_max)):
            n = min(N - 1, int(r() * N))
            xc = int(W * r())
            ymax = H - 1
            if valid is not None:                                # lowest valid row of the column (above the bonnet)
                rows = (valid[b, n, 0, :, xc] > 0.5).nonzero()
                if len(rows) == 0:
                    continue
                ymax = int(rows.max())
            y_lo = int(0.18 * H)
            if ymax <= y_lo + 4:
                continue
            y1 = y_lo + int((ymax - y_lo) * r() ** 0.7)          # the nearer the box, the larger it is in the image
            h = max(4, int((y1 - 0.12 * H) * (0.4 + 0.8 * r())))
            w = max(4, min(W - 1, int(h * (0.8 + 1.7 * r()))))
            y0 = max(0, y1 - h)
            hh = y1 - y0
            if hh < 2:
                continue
            x0 = min(max(0, xc - w // 2), W - w)
            if r() < 0.5:                                        # a crop of another image
                sb, sn = min(B - 1, int(r() * B)), min(N - 1, int(r() * N))
                sy, sx = int((H - hh) * r()), int((W - w) * r())
                patch = images[sb, sn, :, sy:sy + hh, sx:sx + w]
            else:                                                # a car body: flat colour, darker towards the bottom
                col = torch.rand(3, generator=gen).to(dev, dt)
                if r() < 0.5:                                    # most cars are grey, white or black
                    col = col.mean().expand(3) * (0.1 + 1.6 * r())
                patch = (col.view(3, 1, 1) * ramp[:, y0:y1] * (0.9 + 0.2 * torch.rand(1, hh, w, generator=gen).to(dev, dt)))
            out[b, n, :, y0:y1, x0:x0 + w] = patch.clamp(0, 1)
            if r() < 0.5:                                        # shadow band below the box
                s1 = min(H, y1 + max(1, int(H * 0.05 * r())))
                out[b, n, :, y1:s1, x0:x0 + w] *= 0.35 + 0.4 * r()
    return out


def shift_min_diff(a, tgt, k: int):
    """Per cell min over target shifts |dy|, |dx| <= k of the mean abs RGB difference (B, 1, H, W)."""
    d = (a - tgt).abs().mean(1, keepdim=True)
    if k <= 0:
        return d
    H, W = tgt.shape[-2:]
    tp = F.pad(tgt, (k, k, k, k), mode="replicate")
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            if dy or dx:
                d = torch.minimum(d, (a - tp[..., k + dy:k + dy + H, k + dx:k + dx + W]).abs().mean(1, keepdim=True))
    return d


def gate_loss(glog, obs, relit, tgt, w, lo: float, hi: float, shift: int = 1, shift_far: int = 0, far_row: int = 300):
    """Balanced BCE on the copy-gate logit: 1 where the relit pixel matches the target (mean abs RGB < lo, best over
    target shifts of up to `shift` cells), 0 where it does not (> hi), ignored in between and where no camera sees
    the cell.  Returns the loss and the shares of positive and negative cells among the seen target cells."""
    v = (obs[:, 3:4] > 0.5) & (w > 0)
    d = shift_min_diff(relit.detach().float(), tgt, shift)
    if shift_far > shift:                       # rows are 0.1 m of range: far_row = 300 is 30 m
        d = d.clone()
        d[..., far_row:, :] = torch.minimum(d[..., far_row:, :], shift_min_diff(
            relit.detach().float()[..., far_row:, :], tgt[..., far_row:, :], shift_far))
    pos, neg = v & (d < lo), v & (d > hi)
    bce = F.binary_cross_entropy_with_logits(glog.float(), pos.float(), reduction="none")
    lp = (bce * w * pos).sum() / (w * pos).sum().clamp_min(1.0)
    ln = (bce * w * neg).sum() / (w * neg).sum().clamp_min(1.0)
    nv = v.float().sum().clamp_min(1.0)
    return 0.5 * (lp + ln), pos.float().sum() / nv, neg.float().sum() / nv


def relight_loss(relit, obs, tgt, w, scale: float = 0.1):
    """Cauchy loss of the relit camera pixel against the target on the seen target cells (occluders are outliers)."""
    v = (obs[:, 3:4] > 0.5).float() * w
    r = (relit.float() - tgt).abs().mean(1, keepdim=True)
    return (v * torch.log1p((r / scale) ** 2)).sum() / v.sum().clamp_min(1.0)


def color_loss(pred, tgt, w, w_grad: float = 0.5) -> dict:
    """Charbonnier on the colour + L1 on horizontal/vertical colour gradients (keeps markings sharp), weighted."""
    pred = pred.float()
    ch = torch.sqrt((pred - tgt) ** 2 + 1e-6).mean(1, keepdim=True)
    l_c = (w * ch).sum() / w.sum().clamp_min(1.0)
    gx_p, gx_t = pred[..., :, 1:] - pred[..., :, :-1], tgt[..., :, 1:] - tgt[..., :, :-1]
    gy_p, gy_t = pred[..., 1:, :] - pred[..., :-1, :], tgt[..., 1:, :] - tgt[..., :-1, :]
    wx, wy = w[..., :, 1:] * w[..., :, :-1], w[..., 1:, :] * w[..., :-1, :]
    l_g = ((wx * (gx_p - gx_t).abs().mean(1, keepdim=True)).sum() / wx.sum().clamp_min(1.0) +
           (wy * (gy_p - gy_t).abs().mean(1, keepdim=True)).sum() / wy.sum().clamp_min(1.0))
    return {"color": l_c, "grad": l_g, "total": l_c + w_grad * l_g}


@torch.no_grad()
def val(model, loader, dev) -> dict:
    model.eval()
    seg = SegAccumulator(device=dev)
    cm, cb = ColorAccumulator(dev), ColorAccumulator(dev)
    mc = MarkingContrast(dev)
    gate_sum, gate_n = 0.0, 0.0
    road_in, road_w = 0.0, 0.0
    for b in loader:
        x = prepare(b, dev, train=False, prep=(model.cfg.extra or {}).get("prep"))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x["images"], x["rig"], x["pix_valid"], obs_valid=x["obs_valid"])
        seg.add(torch.softmax(upsample_to_fine(crop_gt(out["logits"])), 1), x["codes"])
        tgt, w = color_targets(b, x, dev)
        obs = crop_gt01(out["obs"])
        cm.add(crop_gt01(out["rgb"]), tgt, w, obs)
        cb.add(naive_realmap(obs), tgt, w, obs)
        mc.add("target", tgt, w, x["codes"])
        mc.add("model", crop_gt01(out["rgb"]), w, x["codes"])
        g = crop_gt01(out["gate"])
        v = obs[:, 3:4]
        gate_sum += float((g * v).sum())
        gate_n += float(v.sum())
        if "road" in out:                       # share of the target inside the predicted road mask
            road_in += float((w * (crop_gt01(out["road"]) >= 0.5)).sum())
            road_w += float(w.sum())
    s = seg.summary()
    return {"mIoU": s["mIoU"], "color": cm.summary(), "baseline": cb.summary(), "gate_mean_seen": gate_sum / max(gate_n, 1),
            "paint_contrast_kept": mc.summary()["model"].get("retention"),
            "target_in_road_mask": road_in / road_w if road_w > 0 else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="color_v3")
    ap.add_argument("--head", type=int, default=2, help="colour head version (tanitmap/models/color.py)")
    ap.add_argument("--w-gate", type=float, default=0.5)
    ap.add_argument("--w-relight", type=float, default=1.0)
    ap.add_argument("--gate-lo", type=float, default=0.06, help="copy if the relit pixel is this close (0..1)")
    ap.add_argument("--gate-hi", type=float, default=0.15, help="fill in if the relit pixel is this far")
    ap.add_argument("--gate-shift", type=int, default=1, help="gate match over target shifts up to this (cells)")
    ap.add_argument("--gate-shift-far", type=int, default=0, help="... and up to this beyond --far-m (0: off)")
    ap.add_argument("--far-m", type=float, default=30.0)
    ap.add_argument("--occluders", type=float, default=0.0, help="share of samples with synthetic occluders (v4: 0.5)")
    ap.add_argument("--occ-max", type=int, default=3, help="up to this many occluders per sample")
    ap.add_argument("--dump-aug", default="", help="write the first augmented batch as JPEGs to this directory")
    ap.add_argument("--objmask", action="store_true",
                    help="keep the obstacle-track object boxes out of the colour observation (colour v5): under a box "
                         "the head must generate the road (scripts/data/build_objmask.py)")
    ap.add_argument("--w-mark", type=float, default=4.0, help="colour-loss weight of road-paint cells (v2: 1)")
    ap.add_argument("--init", default="runs/m1_v1/ckpt_best.pt")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--base-lr-mult", type=float, default=0.2, help="pretrained non-backbone parts")
    ap.add_argument("--bb-lr-mult", type=float, default=0.05)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--w-color", type=float, default=5.0)
    ap.add_argument("--w-grad", type=float, default=0.5)
    ap.add_argument("--p-virtual", type=float, default=0.7)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps-smoke", type=int, default=0, help="stop after N steps (smoke test)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    sd = torch.load(paths.ROOT / args.init if not Path(args.init).is_absolute() else args.init,
                    map_location="cpu", weights_only=False)
    cfg = MapperConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in sd["cfg"].items()})
    cfg.pretrained, cfg.color, cfg.color_head = False, True, args.head
    cfg.extra = {**(cfg.extra or {}), "exact_geometry": True}                       # Mapper.coords
    model = Mapper(cfg)
    missing, unexpected = model.load_state_dict(sd.get("ema", sd.get("model")), strict=False)
    assert all(k.startswith("color.") for k in missing) and not unexpected, (missing, unexpected)
    model = model.to(dev)
    run = RunDir(args.run, "train_color", {"args": vars(args), "model": asdict(cfg)})

    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = []
    for sel, mult in ((lambda n: n.startswith("color."), 1.0), (lambda n: n.startswith("backbone.m."), args.bb_lr_mult),
                      (lambda n: not n.startswith(("color.", "backbone.m.")), args.base_lr_mult)):
        ps = [(n, p) for n, p in named if sel(n)]
        groups += [{"params": [p for n, p in ps if p.ndim > 1], "lr_mult": mult, "weight_decay": args.wd},
                   {"params": [p for n, p in ps if p.ndim <= 1], "lr_mult": mult, "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.99))
    ema = EMA(model)
    model.enable_compile()
    cw = torch.tensor(class_weights(), device=dev)

    tr, va = train_val_split(available("train"))
    ds = ColorFrameDataset("train", stride=2, recs=tr, objmask=args.objmask)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True,
                    persistent_workers=True, prefetch_factor=2)
    if len(ds) == 0:
        raise SystemExit("no training clips with colour targets (run scripts/data/build_colormap.py)")
    vds = ColorFrameDataset("train", recs=va, random_t=False, frames=[30, 90, 150], objmask=args.objmask)
    vdl = DataLoader(vds, batch_size=4, shuffle=False, num_workers=2)
    run.log({"event": "start", "train_clips": len(ds.recs), "train_items": len(ds), "val_frames": len(vds),
             "missing_init": len(missing)})
    aug = AugConfig(p_virtual=args.p_virtual, photometric=False)
    gen = torch.Generator().manual_seed(args.seed)
    step, best = 0, 1e9
    agg, t_last = {}, time.time()
    model.train()
    stop = args.max_steps_smoke or args.steps
    while step < stop:
        for b in dl:
            if step >= stop:
                break
            lr = cosine_lr(step, args.steps, args.warmup, args.lr)
            for g in opt.param_groups:
                g["lr"] = lr * g["lr_mult"]
            x = prepare(b, dev, train=True, aug=aug, gen=gen, prep=(model.cfg.extra or {}).get("prep"))
            tgt, w = color_targets(b, x, dev)
            images, tgt = photometric_shared(x["images"], tgt, gen)
            if args.occluders > 0:
                ov, pv = x["obs_valid"], x["pix_valid"]
                ov = None if ov is None else ov[:, :, :1]          # channel 0: not the ego body
                vm = ov if pv is None else (pv if ov is None else pv * ov)
                images = paste_occluders(images, gen, args.occluders, args.occ_max, vm)
            if args.dump_aug and step == 0:
                from PIL import Image
                Path(args.dump_aug).mkdir(parents=True, exist_ok=True)
                for i in range(min(8, images.shape[0])):
                    a = (images[i, 0].float().clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
                    Image.fromarray(a).save(Path(args.dump_aug) / f"aug_{i}.jpg", quality=88)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(images, x["rig"], x["pix_valid"], obs_valid=x["obs_valid"])
            Ls = map_loss(crop_gt(out["logits"]), crop_gt(out["cov_logit"]), x["frac"], x["seen"], cw)
            wl = w * (1 + (args.w_mark - 1) * paint_mask(x["codes"]).unsqueeze(1).float()) if args.w_mark != 1 else w
            Lc = color_loss(crop_gt01(out["rgb"]), tgt, wl, args.w_grad)
            loss = Ls["loss"] + args.w_color * Lc["total"]
            if args.head >= 2:
                obs01 = crop_gt01(out["obs"])
                relit = crop_gt01(out["obs_relit"])
                Lg, pos, neg = gate_loss(crop_gt01(out["gate_logit"]), obs01, relit, tgt, w, args.gate_lo, args.gate_hi,
                                         args.gate_shift, args.gate_shift_far, int(args.far_m * 10))
                Lr = relight_loss(relit, obs01, tgt, w)
                loss = loss + args.w_gate * Lg + args.w_relight * Lr
                for k, v in (("gate", Lg), ("relight", Lr), ("gate_pos", pos), ("gate_neg", neg)):
                    agg[k] = agg.get(k, 0.0) + float(v)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model, step)
            step += 1
            for k, v in (("loss", loss), ("sem", Ls["loss"]), ("color", Lc["color"]), ("grad", Lc["grad"])):
                agg[k] = agg.get(k, 0.0) + float(v)
            agg["n"] = agg.get("n", 0) + 1
            if step % 50 == 0 or step == stop:
                dt = time.time() - t_last
                t_last = time.time()
                rec = {k: v / agg["n"] for k, v in agg.items() if k != "n"}
                rec.update({"step": step, "lr": lr, "gnorm": float(gn), "it_s": agg["n"] / max(dt, 1e-6),
                            "mem_GB": torch.cuda.max_memory_allocated() / 1e9, "n_cam": int(images.shape[1]),
                            "target_cells": float((w > 0).float().mean())})
                run.log(rec)
                run.progress(step, args.steps, loss=rec["loss"], best_L1=best)
                agg = {}
            if step % args.val_every == 0 or step == args.steps:
                s = val(ema.model, vdl, dev)
                model.train()
                run.log({"step": step, "val": s})
                L1 = s["color"]["all"]["L1"] or 1e9
                if L1 < best:
                    best = L1
                    run.save({"ema": ema.model.state_dict(), "step": step, "cfg": asdict(cfg), "val": s}, "ckpt_best.pt")
            if step % args.ckpt_every == 0 or step == args.steps:
                run.save({"model": model.state_dict(), "ema": ema.model.state_dict(), "opt": opt.state_dict(),
                          "step": step, "best": best, "cfg": asdict(cfg)}, "ckpt_last.pt")
    run.progress(step, args.steps, status="done", best_L1=best)
    run.log({"event": "done", "best_L1": best})


if __name__ == "__main__":
    main()
