#!/usr/bin/env python
"""Copy a checkpoint with another image source in its data preparation, to score the same weights on another input.

  python scripts/eval/with_source.py --ckpt runs/m2_v3/ckpt_best.pt --source b1080 --write runs/m2_v3_1080
  python scripts/eval/with_source.py --ckpt runs/m1_v2/ckpt_best.pt --source 960 --write runs/m1_v2_in960

b1080 = the native 1920-pixel ground band, 960 = the 960x540 packs.  Input scales are defined on the 960-pixel
reference, so both sources reach the network at the same size; only the detail differs.  The evaluation clips hold
every frame in both sources.  Weights are copied unchanged (EMA), with the configuration and the step.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap import paths  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--source", required=True, choices=("b1080", "960"))
    ap.add_argument("--write", required=True, help="run directory of the copy")
    a = ap.parse_args()
    sd = torch.load(paths.ROOT / a.ckpt, map_location="cpu", weights_only=False)
    extra = dict(sd["cfg"].get("extra") or {})
    prep = dict(extra.get("prep") or {})
    old = prep.pop("source", "") or "960"
    if a.source != "960":
        prep["source"] = a.source
    sd["cfg"]["extra"] = {**extra, "prep": prep}
    d = paths.ROOT / a.write
    if (d / "ckpt_last.pt").exists():
        raise SystemExit(f"{d} is a training run; choose another directory")
    d.mkdir(parents=True, exist_ok=True)
    torch.save({k: sd[k] for k in ("ema", "cfg", "step") if k in sd}, d / "ckpt_best.pt")
    print(f"wrote {d / 'ckpt_best.pt'}: source {old} -> {a.source}, prep {prep}")


if __name__ == "__main__":
    main()
