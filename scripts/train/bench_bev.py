#!/usr/bin/env python
"""BEV network fwd+bwd timing: eager vs channels_last vs torch.compile (B=24, bf16 autocast)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap.models.bevnet import BEVNet  # noqa: E402


def run(cl: bool, comp: bool, B=24, reps=6):
    torch.backends.cudnn.benchmark = True
    net = BEVNet().cuda().train()
    if cl:
        net = net.to(memory_format=torch.channels_last)
    f = torch.compile(net) if comp else net
    opt = torch.optim.AdamW(net.parameters(), 1e-4)
    mf = torch.channels_last if cl else torch.contiguous_format
    x04 = torch.randn(B, 32, 256, 160, device="cuda").contiguous(memory_format=mf)
    x08 = torch.randn(B, 128, 128, 80, device="cuda").contiguous(memory_format=mf)
    ts = []
    for i in range(reps + 2):
        torch.cuda.synchronize()
        t = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = f(x04, x08)
        loss = out["logits"].float().square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        if i >= 2:
            ts.append(time.time() - t)
    print(f"channels_last={cl} compile={comp}: {1e3 * sum(ts) / len(ts):.0f} ms/step  peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB",
          flush=True)


if __name__ == "__main__":
    for cl, comp in [(False, False), (True, False), (False, True), (True, True)]:
        try:
            run(cl, comp)
        except Exception as e:
            print("FAIL", cl, comp, repr(e)[:300], flush=True)
