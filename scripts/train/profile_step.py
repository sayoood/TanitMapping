#!/usr/bin/env python
"""torch.profiler breakdown of one training step (GPU kernel time per op)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap.data.batch import AugConfig, prepare  # noqa: E402
from tanitmap.data.datasets import FrameDataset, available  # noqa: E402
from tanitmap.models.mapper import Mapper, MapperConfig, crop_gt  # noqa: E402
from tanitmap.train.losses import DEFAULT_CLASS_W, map_loss  # noqa: E402


def main():
    dev = "cuda"
    torch.backends.cudnn.benchmark = True
    ds = FrameDataset("train", recs=available("train")[:20])
    b = torch.utils.data.default_collate([ds[i] for i in range(8)])
    model = Mapper(MapperConfig()).to(dev).train()
    cw = torch.tensor(DEFAULT_CLASS_W, device=dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    gen = torch.Generator().manual_seed(0)

    def step():
        x = prepare(b, dev, train=True, aug=AugConfig(p_virtual=1.0, nv_probs=(0, 1, 0), widths=(768,)), gen=gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x["images"], x["rig"], x["pix_valid"])
        L = map_loss(crop_gt(out["logits"]), crop_gt(out["cov_logit"]), x["frac"], x["seen"], cw)
        opt.zero_grad()
        L["loss"].backward()
        opt.step()

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        step()
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=40, max_name_column_width=60))


if __name__ == "__main__":
    main()
