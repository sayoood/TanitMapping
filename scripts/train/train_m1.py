#!/usr/bin/env python
"""Stage 1/2: train the Mode-1 per-frame mapper with rig randomisation.

  python scripts/train/train_m1.py --run m1_base --steps 40000 --bs 8
  (--init-bev runs/prior/ckpt_best.pt loads the Stage-0 map prior into the BEV network)
  (--freeze-backbone-steps N keeps the foundation backbone frozen for the first N steps)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap import paths  # noqa: E402
from tanitmap.data.batch import AugConfig, prepare  # noqa: E402
from tanitmap.data.datasets import FrameDataset, available, pack_args, train_val_split  # noqa: E402
from tanitmap.eval.metrics import SegAccumulator, upsample_to_fine  # noqa: E402
from tanitmap.models.mapper import Mapper, MapperConfig, crop_gt  # noqa: E402
from tanitmap.train.common import EMA, RunDir, cosine_lr  # noqa: E402
from tanitmap.train.losses import DEFAULT_CLASS_W, map_loss  # noqa: E402


def class_weights() -> list[float]:
    p = paths.DATA / "class_freq.json"
    if p.exists():
        return json.loads(p.read_text())["weights"]
    import numpy as np
    from tanitmap.data.datasets import GTPACK
    from tanitmap.data.jpk import JpkReader

    tot = np.zeros(9)
    for r in available("train")[::10]:
        h = np.array(JpkReader(GTPACK / f"{r.sha12}.gtk").header["class_hist"], np.float64)
        tot += h.sum(0)
    f = tot[:8] / tot[:8].sum()
    w = np.clip((np.median(f) / np.maximum(f, 1e-9)) ** 0.5, 0.5, 5.0)
    p.write_text(json.dumps({"freq": f.tolist(), "weights": w.tolist(), "unseen_share": float(tot[8] / tot.sum())}))
    return w.tolist()


@torch.no_grad()
def quick_val(model, loader, dev, max_batches=999, prep: dict | None = None) -> dict:
    model.eval()
    acc = SegAccumulator(device=dev)
    for i, b in enumerate(loader):
        if i >= max_batches:
            break
        x = prepare(b, dev, train=False, prep=prep)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x["images"], x["rig"], x["pix_valid"])
        prob = torch.softmax(upsample_to_fine(crop_gt(out["logits"])), 1)
        acc.add(prob, x["codes"])
    return acc.summary()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="m1_base")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--bb-lr-mult", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--backbone", default="dinov3_convnext_tiny")
    ap.add_argument("--freeze-backbone-steps", type=int, default=2000)
    ap.add_argument("--init-bev", default="")
    ap.add_argument("--init", default="", help="full model checkpoint to start from")
    ap.add_argument("--p-virtual", type=float, default=0.7)
    ap.add_argument("--rig-filter", default="", help="train only on rig A or B (cross-rig experiment)")
    ap.add_argument("--refresh-every", type=int, default=1000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--snapshot-every", type=int, default=8000, help="keep EMA snapshots for matched-step ablations")
    ap.add_argument("--stop-at", type=int, default=0, help="stop early but keep the --steps LR schedule (ablations)")
    ap.add_argument("--anchors", choices=["elev", "metric"], default="elev",
                    help="ablation: 'metric' = fixed-height hypotheses instead of elevation angles")
    ap.add_argument("--no-jfe", action="store_true", help="ablation: no Jacobian Footprint Encoding")
    # recipe experiments (Mode-1 improvement batch)
    ap.add_argument("--band", choices=["", "stretch"], default="", help="feed the ground band stretched to full rows")
    ap.add_argument("--in-scale", type=float, default=1.0, help="isotropic input scale (real cameras, virtual widths)")
    ap.add_argument("--source", choices=["", "b1080"], default="",
                    help="b1080: train on the native-resolution ground band (every 4th GT row of the training clips)")
    ap.add_argument("--scale-range", default="0.6,1.0", help="random real-camera scale range in training")
    ap.add_argument("--virt-widths", default="640,768,896", help="virtual camera widths in training")
    ap.add_argument("--cw-cap", type=float, default=5.0, help="upper clip of the inverse-sqrt-frequency class weights")
    ap.add_argument("--dice-per-frame", action="store_true")
    ap.add_argument("--freeze-stages", type=int, default=2, help="frozen backbone stages (0 = all trainable)")
    ap.add_argument("--near02", type=float, default=0.0,
                    help="> 0: lift stride-4 features also to the 0.2 m grid for x < NEAR02 metres")
    ap.add_argument("--w-thin", type=float, default=0.0,
                    help="weight of the thin-class tolerance soft-F1 loss (losses.thin_f1_loss), as in train_m2")
    ap.add_argument("--clip-frac", type=float, default=1.0,
                    help="< 1: train on this fixed share of the training clips (data-scaling test); the subset is "
                         "chosen by a hash of the clip id, independent of the seed and of the hold-out split")
    ap.add_argument("--second", default="", help="second recorded camera in every sample, <camera>.<pack>, e.g. "
                                                 "camera_front_tele_30fov.t1280 (scripts/data/fetch_upstream_cams.py)")
    ap.add_argument("--p-second", type=float, default=0.8, help="share of the training batches that use it")
    ap.add_argument("--elev8", default="", help="elevation hypotheses in degrees, odd count, 0 in the middle (default: the "
                                                "model's -2,-1,0,1,2).  A tele camera needs finer steps: a degree is more pixels")
    ap.add_argument("--elev4", default="", help="same for the 0.4 m grid (default -1,0,1)")
    ap.add_argument("--ckpt-lift", action="store_true", help="recompute the lifting in the backward pass: less memory")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # no per-shape search for the fastest convolution: the shapes vary (widths, camera counts) and every new one would
    # cost up to a minute on a shared GPU, for no measurable gain afterwards
    torch.backends.cudnn.benchmark = False
    cfg = MapperConfig(backbone=args.backbone, anchors=args.anchors, jfe=not args.no_jfe,
                       freeze_stages=args.freeze_stages, near02=args.near02)
    cfg.ckpt_lift = args.ckpt_lift
    for k in ("elev8", "elev4"):
        if getattr(args, k):
            v = tuple(float(a) for a in getattr(args, k).split(","))
            if len(v) % 2 == 0 or v[len(v) // 2] != 0:
                raise SystemExit(f"--{k}: odd count with 0 in the middle expected")
            setattr(cfg, k, v)
    prep = {k: v for k, v in (("band", args.band), ("in_scale", args.in_scale), ("source", args.source),
                              ("second", args.second))
            if v not in ("", 1.0)}
    if prep:
        cfg.extra["prep"] = prep
    cfg.extra["exact_geometry"] = True                              # Mapper.coords
    run = RunDir(args.run, "train_m1", {"args": vars(args), "model": asdict(cfg)})
    model = Mapper(cfg).to(dev)
    if args.init:
        sd = torch.load(args.init, map_location="cpu", weights_only=False)
        rep = model.load_state_dict(sd.get("ema", sd.get("model", sd)), strict=False)
        run.log({"init": args.init, "missing": rep.missing_keys, "unexpected": rep.unexpected_keys})
        if cfg.jfe and not (sd.get("cfg") or {}).get("jfe", True):
            model.zero_footprint_inputs()
            run.log({"event": "footprint encoding starts from zero"})
    if args.init_bev:
        sd = torch.load(args.init_bev, map_location="cpu", weights_only=False)
        bev = {k[len("bev."):]: v for k, v in sd["ema"].items() if k.startswith("bev.")}
        missing, unexpected = model.bev.load_state_dict(bev, strict=False)
        run.log({"init_bev": args.init_bev, "missing": missing, "unexpected": unexpected})
    n_par = sum(p.numel() for p in model.parameters())
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    bb = [p for n, p in named if n.startswith("backbone.m.")]
    groups = []
    for is_bb, mult in ((True, args.bb_lr_mult), (False, 1.0)):
        sel = [(n, p) for n, p in named if n.startswith("backbone.m.") == is_bb]
        dec = [p for n, p in sel if p.ndim > 1]                      # no weight decay on norms, biases, tokens
        nod = [p for n, p in sel if p.ndim <= 1]
        groups += [{"params": dec, "lr_mult": mult, "weight_decay": args.wd},
                   {"params": nod, "lr_mult": mult, "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.99))
    ema = EMA(model)
    model.enable_compile()
    step = 0
    best = -1.0
    if args.resume and (run.dir / "ckpt_last.pt").exists():
        sd = torch.load(run.dir / "ckpt_last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(sd["model"])
        ema.model.load_state_dict(sd["ema"])
        opt.load_state_dict(sd["opt"])
        step, best = sd["step"], sd.get("best", -1.0)
    cw_list = class_weights()
    if args.cw_cap != 5.0:                                     # recipe experiment: heavier rare classes
        import numpy as np
        f = np.array(json.loads((paths.DATA / "class_freq.json").read_text())["freq"])
        cw_list = np.clip((np.median(f) / np.maximum(f, 1e-9)) ** 0.5, 0.5, args.cw_cap).tolist()
    cw = torch.tensor(cw_list, device=dev)


    def in_subset(sha12: str) -> bool:
        h = int(hashlib.sha256(f"clipfrac:{sha12}".encode()).hexdigest()[:8], 16)
        return h < args.clip_frac * 0x100000000

    def train_recs():
        tr, _ = train_val_split(available("train", source=args.source))
        if args.rig_filter:
            tr = [r for r in tr if r.rig == args.rig_filter]
        return [r for r in tr if in_subset(r.sha12)] if args.clip_frac < 1.0 else tr

    def make_loader():
        recs = train_recs()
        ds = FrameDataset("train", stride=2, recs=recs, **pack_args(prep))
        return recs, ds, DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=args.workers, pin_memory=True,
                                    drop_last=True, persistent_workers=False, prefetch_factor=4)

    recs, ds, dl = make_loader()
    # model selection on held-out TRAIN clips (both rigs); the eval split is only used for reporting
    _, vrecs = train_val_split(available("train", source=args.source))
    vds = FrameDataset("train", recs=vrecs, random_t=False, frames=[30, 90, 150], **pack_args(prep))
    vdl = DataLoader(vds, batch_size=8, shuffle=False, num_workers=4)
    run.log({"event": "start", "params_M": n_par / 1e6, "train_clips": len(recs), "train_items": len(ds),
             "val_frames": len(vds)})
    aug = AugConfig(p_virtual=args.p_virtual, p_second=args.p_second, scale_range=tuple(float(v) for v in args.scale_range.split(",")),
                    widths=tuple(int(v) for v in args.virt_widths.split(",")))
    gen = torch.Generator().manual_seed(args.seed + step)
    model.train()
    t_last = time.time()
    agg = {}
    while step < args.steps:
        if step > 0 and len(train_recs()) != len(recs):         # frames still arriving: refresh
            recs, ds, dl = make_loader()
            run.log({"event": "refresh", "train_clips": len(recs), "step": step})
        for b in dl:
            if step >= args.steps:
                break
            frozen = step < args.freeze_backbone_steps
            for p in bb:
                p.requires_grad_(not frozen)
            lr = cosine_lr(step, args.steps, args.warmup, args.lr)
            for g in opt.param_groups:
                g["lr"] = lr * g["lr_mult"]
            x = prepare(b, dev, train=True, aug=aug, gen=gen, prep=prep)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x["images"], x["rig"], x["pix_valid"])
            L = map_loss(crop_gt(out["logits"]), crop_gt(out["cov_logit"]), x["frac"], x["seen"], cw,
                         dice_per_frame=args.dice_per_frame, w_thin=args.w_thin)
            opt.zero_grad(set_to_none=True)
            L["loss"].backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model, step)
            step += 1
            for k in ("loss", "ce", "dice", "cov", "thin"):
                if k in L:
                    agg[k] = agg.get(k, 0.0) + float(L[k])
            agg["n"] = agg.get("n", 0) + 1
            if step % 50 == 0:
                dt = time.time() - t_last
                t_last = time.time()
                rec = {k: v / agg["n"] for k, v in agg.items() if k != "n"}
                rec.update({"step": step, "lr": lr, "gnorm": float(gn), "it_s": 50 / dt,
                            "mem_GB": torch.cuda.max_memory_allocated() / 1e9, "virtual": x["virtual"],
                            "n_cam": int(x["images"].shape[1]), "img_hw": list(x["images"].shape[-2:])})
                run.log(rec)
                run.progress(step, args.steps, loss=rec["loss"], best_mIoU=best)
                agg = {}
            if step % args.val_every == 0 or step == args.steps:
                s = quick_val(ema.model, vdl, dev, prep=prep)
                model.train()
                run.log({"step": step, "val": {"mIoU": s["mIoU"], "mIoU_all8": s["mIoU_all8"], "iou": s["iou"],
                                               "ece": s["ece"], "by_range": {k: v["mIoU"] for k, v in s["by_range"].items()}}})
                if s["mIoU"] > best:
                    best = s["mIoU"]
                    run.save({"ema": ema.model.state_dict(), "step": step, "cfg": asdict(cfg), "val": s}, "ckpt_best.pt")
            if step % args.refresh_every == 0 and len(train_recs()) != len(recs):
                break
            if step % args.ckpt_every == 0 or step == args.steps:
                run.save({"model": model.state_dict(), "ema": ema.model.state_dict(), "opt": opt.state_dict(),
                          "step": step, "best": best, "cfg": asdict(cfg)}, "ckpt_last.pt")
            if args.snapshot_every and step % args.snapshot_every == 0:
                run.save({"ema": ema.model.state_dict(), "step": step, "cfg": asdict(cfg)}, f"ckpt_s{step}.pt")
            if args.stop_at and step >= args.stop_at:
                run.save({"ema": ema.model.state_dict(), "step": step, "cfg": asdict(cfg)}, f"ckpt_s{step}.pt")
                run.progress(step, args.steps, status="done", best_mIoU=best)
                run.log({"event": "stopped_early", "step": step, "best_mIoU": best})
                return
    run.progress(step, args.steps, status="done", best_mIoU=best)
    run.log({"event": "done", "best_mIoU": best})


if __name__ == "__main__":
    main()
