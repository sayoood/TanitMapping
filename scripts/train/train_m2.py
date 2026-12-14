#!/usr/bin/env python
"""Stage 3: train Mode 2 (temporal memory + ego-motion correction) on frame sequences, initialised from Mode 1.

  python scripts/train/train_m2.py --run m2_base --init runs/m1_base/ckpt_best.pt --steps 15000

Odometry noise is injected on every step (Gaussian + occasional glitches); the pose corrector is supervised
with the true relative pose (Gaussian NLL with predicted std).  The rig (real or virtual) is fixed within a
sequence, as on a real car.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap.data.batch import AugConfig, prepare  # noqa: E402
from tanitmap.data.datasets import SequenceDataset, available, train_val_split  # noqa: E402
from tanitmap.geometry.bev import se2_from_se3  # noqa: E402
from tanitmap.models.mapper import Mapper, MapperConfig, crop_gt  # noqa: E402
from tanitmap.models.temporal import TemporalMapper, se2  # noqa: E402
from tanitmap.train.common import EMA, RunDir, cosine_lr  # noqa: E402
from tanitmap.train.losses import map_loss  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_m1 import class_weights  # noqa: E402


def rel_pose(P: torch.Tensor) -> torch.Tensor:
    """P (B, L, 4, 4) T_world_rig -> (B, L, 3, 3) SE(2) T_{t <- t-1} (index 0 = identity)."""
    B, L = P.shape[:2]
    rel = torch.linalg.inv(P[:, 1:]) @ P[:, :-1]
    out = se2_from_se3(rel)
    eye = torch.eye(3, dtype=out.dtype, device=out.device).expand(B, 1, 3, 3)
    return torch.cat([eye, out], 1)


def noisy(T: torch.Tensor, gen, scale: float = 1.0) -> torch.Tensor:
    """Odometry noise: 2 cm + 3 % of the step, 0.3 deg, and 10 % glitches of up to 0.6 m / 1.5 deg."""
    B = T.shape[0]
    dev = T.device
    step = T[:, :2, 2].norm(dim=-1)

    def rn(*s):
        return torch.randn(*s, generator=gen).to(dev, T.dtype)

    st = (0.02 + 0.03 * step) * scale
    dx, dy = rn(B) * st, rn(B) * st
    dr = rn(B) * math.radians(0.3) * scale
    g = (torch.rand(B, generator=gen) < 0.1).to(dev)
    dx = dx + g * (torch.rand(B, generator=gen).to(dev, T.dtype) - 0.5) * 1.2 * scale
    dy = dy + g * (torch.rand(B, generator=gen).to(dev, T.dtype) - 0.5) * 1.2 * scale
    dr = dr + g * (torch.rand(B, generator=gen).to(dev, T.dtype) - 0.5) * math.radians(3.0) * scale
    return se2(dx, dy, dr) @ T


def se2_params(T: torch.Tensor) -> torch.Tensor:
    return torch.stack([T[:, 0, 2], T[:, 1, 2], torch.atan2(T[:, 1, 0], T[:, 0, 0])], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="m2_base")
    ap.add_argument("--init", required=True)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--bs", type=int, default=3)
    ap.add_argument("--len", type=int, default=6, help="frames per truncated-BPTT chunk")
    ap.add_argument("--chunks", type=int, default=3, help="chunks per sequence; the memory carries across chunks")
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--bb-lr-mult", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--p-virtual", type=float, default=0.5)
    ap.add_argument("--noise", type=float, default=1.0)
    ap.add_argument("--w-pose", type=float, default=0.1)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--w-thin", type=float, default=0.0,
                    help="weight of the thin-class tolerance soft-F1 loss (tanitmap/train/losses.py; m2_v2: 0.5)")
    ap.add_argument("--init-m2", default="", help="start from this Mode-2 checkpoint (its EMA weights); --init still "
                                                  "gives the configuration")
    ap.add_argument("--init-memory", default="", help="take only the memory (fusion and motion correction, everything "
                    "outside the Mode-1 network) from this Mode-2 checkpoint; the Mode-1 part comes from --init")
    ap.add_argument("--p-native", type=float, default=0.0,
                    help="share of the batches drawn from the native-resolution band packs (b1080), whose training "
                         "clips keep every 4th row: windows at 0.4 s instead of 0.1-0.3 s.  The checkpoint then "
                         "reads the native source")
    args = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    sd = torch.load(args.init, map_location="cpu", weights_only=False)
    cfg = MapperConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in sd["cfg"].items()})
    # the Mode-1 data preparation carries over (band, input scale).  10 Hz windows exist only in the 960x540 packs
    # (the native-resolution band keeps every 4th row of a training clip), so without --p-native a native source is
    # dropped.  Input scales are defined on the 960-pixel reference, so both sources give the same network input size
    prep = dict((cfg.extra or {}).get("prep") or {})
    if args.p_native > 0:
        prep["source"] = "b1080"
        cfg.extra = {**(cfg.extra or {}), "prep": prep}
    elif prep.pop("source", None):
        cfg.extra = {**{k: v for k, v in cfg.extra.items() if k != "prep"}, **({"prep": prep} if prep else {})}
    prep = prep or None
    cfg.extra = {**(cfg.extra or {}), "exact_geometry": True}       # Mapper.coords, also when --init was trained without
    m1_args = {}                                    # the Mode-1 run's training augmentation ranges
    if (Path(args.init).parent / "config.json").exists():
        m1_args = json.loads((Path(args.init).parent / "config.json").read_text()).get("args", {})
    m1 = Mapper(cfg)
    m1.load_state_dict(sd["ema"])
    model = TemporalMapper(m1).to(dev)
    if args.init_m2:                                # continue a Mode-2 model (e.g. longer training, new loss)
        s2 = torch.load(args.init_m2, map_location="cpu", weights_only=False)
        model.load_state_dict(s2.get("ema", s2.get("model")))
    if args.init_memory:                            # a newer Mode-1 network with the memory of an earlier Mode-2 model
        s2 = torch.load(args.init_memory, map_location="cpu", weights_only=False)
        mem = {k: v for k, v in s2.get("ema", s2.get("model")).items() if not k.startswith("m1.")}
        own = {k for k in model.state_dict() if not k.startswith("m1.")}
        if set(mem) != own:
            raise ValueError(f"--init-memory: the memory parts differ: {sorted(set(mem) ^ own)[:8]}")
        model.load_state_dict(mem, strict=False)
    run = RunDir(args.run, "train_m2", {"args": vars(args), "model": asdict(cfg)})
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = []
    for is_bb, mult in ((True, args.bb_lr_mult), (False, 1.0)):
        sel = [(n, p) for n, p in named if n.startswith("m1.backbone.m.") == is_bb]
        groups += [{"params": [p for _, p in sel if p.ndim > 1], "lr_mult": mult, "weight_decay": 0.05},
                   {"params": [p for _, p in sel if p.ndim <= 1], "lr_mult": mult, "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.05, betas=(0.9, 0.99))
    ema = EMA(model, 0.999)
    model.m1.enable_compile()
    step = 0
    if args.resume and (run.dir / "ckpt_last.pt").exists():
        s = torch.load(run.dir / "ckpt_last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"])
        ema.model.load_state_dict(s["ema"])
        opt.load_state_dict(s["opt"])
        step = s["step"]
    cw = torch.tensor(class_weights(), device=dev)

    def batches(source: str, steps: tuple):
        ds = SequenceDataset("train", length=args.len * args.chunks, steps=steps, windows_per_clip=8, source=source,
                             recs=train_val_split(available("train", source=source))[0],
                             # a second camera (front tele) exists only for the rows of the native band packs
                             second=(prep or {}).get("second", "") if source else "")
        dl = DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=args.workers, drop_last=True,
                        persistent_workers=True, prefetch_factor=2, collate_fn=None)
        run.log({"event": "data", "source": source or "960", "seqs": len(ds)})
        while True:
            yield from dl

    grid, native = batches("", (1, 2, 3)), batches("b1080", (1,))         # workers start with the first batch
    aug = AugConfig(p_virtual=args.p_virtual,
                    scale_range=tuple(float(v) for v in m1_args.get("scale_range", "0.6,1.0").split(",")),
                    widths=tuple(int(v) for v in m1_args.get("virt_widths", "640,768,896").split(",")))
    gen = torch.Generator().manual_seed(args.seed + 17 + step)
    run.log({"event": "start"})
    model.train()
    t_last = time.time()
    agg = {}
    while step < args.steps:
        is_native = args.p_native > 0 and float(torch.rand(1, generator=gen)) < args.p_native
        b = next(native if is_native else grid)
        Ltot = b["img"].shape[1]
        Lc = args.len                                                 # frames per truncated-BPTT chunk
        P = b["pose"].to(dev).double()
        T_true = rel_pose(P).float()                                  # (B, Ltot, 3, 3)
        dt = (b["t_us"][:, 1:] - b["t_us"][:, :-1]).float().to(dev) / 1e6
        dt = torch.cat([torch.zeros_like(dt[:, :1]), dt], 1)
        seq_seed = int(torch.randint(1 << 30, (1,), generator=gen))
        state = None
        mirrored = None
        M = torch.diag(torch.tensor([1.0, -1.0, 1.0], device=dev))
        for c0 in range(0, Ltot, Lc):                                 # the state runs on across chunks
            if step >= args.steps:
                break
            lr = cosine_lr(step, args.steps, args.warmup, args.lr)
            for g in opt.param_groups:
                g["lr"] = lr * g["lr_mult"]
            if state is not None:                                     # truncate the gradient, keep the memory
                state = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in state.items()}
            losses, pose_l = [], []
            for t in range(c0, min(Ltot, c0 + Lc)):
                bt = {k: v[:, t] for k, v in b.items() if torch.is_tensor(v) and v.ndim >= 2 and v.shape[1] == Ltot}
                g_t = torch.Generator().manual_seed(seq_seed)         # same rig / ISP / mirror for the sequence
                x = prepare(bt, dev, train=True, aug=aug, gen=g_t, prep=prep)
                if mirrored is None:
                    mirrored = x["mirrored"]
                Tt = torch.where(mirrored.view(-1, 1, 1), M @ T_true[:, t] @ M, T_true[:, t])
                Tn = noisy(Tt, gen, args.noise) if t > 0 else None
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out, state = model.step(x["images"], x["rig"], state, Tn, dt[:, t], x["pix_valid"])
                Lm = map_loss(crop_gt(out["logits"]), crop_gt(out["cov_logit"]), x["frac"], x["seen"], cw,
                              w_thin=args.w_thin)
                if "thin" in Lm:
                    agg["thin"] = agg.get("thin", 0.0) + float(Lm["thin"])
                    agg["n_thin"] = agg.get("n_thin", 0) + 1
                losses.append((0.5 + 0.5 * t / max(1, Ltot - 1)) * Lm["loss"])
                if t > 0 and "dpose" in state:
                    target = se2_params(Tt @ torch.linalg.inv(Tn))
                    mu, ls = state["dpose"], state["dpose_logstd"]
                    scale = torch.tensor([1.0, 1.0, 20.0], device=dev)  # 1 rad ~ 20 m in the loss
                    pose_l.append((0.5 * ((target - mu) * scale / ls.exp()) ** 2 + ls).mean())
                    agg["pose_err_m"] = agg.get("pose_err_m", 0.0) + float((target[:, :2] - mu[:, :2]).norm(dim=-1).mean())
                    agg["noise_m"] = agg.get("noise_m", 0.0) + float(target[:, :2].norm(dim=-1).mean())
                    agg["n_pose"] = agg.get("n_pose", 0) + 1
            loss = torch.stack(losses).mean()
            if pose_l:
                loss = loss + args.w_pose * torch.stack(pose_l).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model, step)
            step += 1
            agg["loss"] = agg.get("loss", 0.0) + float(loss.detach())
            agg["n"] = agg.get("n", 0) + 1
            agg["n_native"] = agg.get("n_native", 0) + is_native
            if step % 25 == 0:
                dtm = time.time() - t_last
                t_last = time.time()
                rec = {"step": step, "lr": lr, "loss": agg["loss"] / agg["n"], "gnorm": float(gn), "it_s": 25 / dtm,
                       "mem_GB": torch.cuda.max_memory_allocated() / 1e9, "seq_len": Ltot, "chunk": Lc}
                if args.p_native > 0:
                    rec["native"] = agg["n_native"] / agg["n"]
                if agg.get("n_thin"):
                    rec["thin"] = agg["thin"] / agg["n_thin"]
                if agg.get("n_pose"):
                    rec["pose_err_m"] = agg["pose_err_m"] / agg["n_pose"]
                    rec["noise_m"] = agg["noise_m"] / agg["n_pose"]
                run.log(rec)
                run.progress(step, args.steps, loss=rec["loss"])
                agg = {}
            if step % args.ckpt_every == 0 or step == args.steps:
                run.save({"model": model.state_dict(), "ema": ema.model.state_dict(), "opt": opt.state_dict(),
                          "step": step, "cfg": asdict(cfg)}, "ckpt_last.pt")
                run.save({"ema": ema.model.state_dict(), "step": step, "cfg": asdict(cfg)}, "ckpt_best.pt")
    run.progress(step, args.steps, status="done")
    run.log({"event": "done"})


if __name__ == "__main__":
    main()
