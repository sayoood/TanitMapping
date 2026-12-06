"""Shared training utilities: EMA, cosine schedule, checkpoints, JSONL logs and a progress file the UI polls."""
from __future__ import annotations

import copy
import json
import math
import os
import time
from pathlib import Path

import torch

from .. import paths


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.9995):
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int):
        d = min(self.decay, (1 + step) / (10 + step))
        msd = model.state_dict()
        for k, v in self.model.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


def cosine_lr(step: int, total: int, warmup: int, base: float, final_frac: float = 0.02) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * (final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * p)))


class RunDir:
    def __init__(self, name: str, kind: str, config: dict):
        self.dir = paths.RUNS / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.kind = kind
        (self.dir / "config.json").write_text(json.dumps(config, indent=1, default=str))
        self.log_f = open(self.dir / "log.jsonl", "a")
        self.t0 = time.time()

    def log(self, rec: dict):
        rec = {"time": time.time(), **rec}
        self.log_f.write(json.dumps(rec, default=float) + "\n")
        self.log_f.flush()

    def progress(self, step: int, total: int, status: str = "running", **extra):
        el = time.time() - self.t0
        rate = step / max(el, 1e-6)
        eta = (total - step) / rate if rate > 0 else None
        rec = {"kind": self.kind, "step": step, "total": total, "status": status, "elapsed_s": round(el),
               "eta_s": None if eta is None else round(eta), "pid": os.getpid(), "updated": time.time(), **extra}
        tmp = self.dir / "progress.json.tmp"
        tmp.write_text(json.dumps(rec, default=float))
        tmp.replace(self.dir / "progress.json")

    def save(self, state: dict, name: str):
        p = self.dir / name
        torch.save(state, str(p) + ".tmp")
        os.replace(str(p) + ".tmp", p)
        return p
