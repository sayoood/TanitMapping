#!/usr/bin/env python
"""Pick the recipe changes for the combined Mode-1 run from the matched-step experiments.

  python scripts/eval/choose_m1_combo.py --stop 16000      # prints the train_m1.py flags, or "none"

Each experiment run m1x_<name> trained one change on the main LR schedule up to --stop. It is compared on the
held-out train clips (suite 'holdout') with the main run's snapshot at the same step. A change is kept if it
gains more than --min-gain mIoU. The kept changes are composable flags. The decision is written to
runs/eval/holdout/combo_decision.json and explained on stderr; stdout carries only the flags.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap import paths  # noqa: E402

EXPS = {"m1x_band": "--band stretch",
        "m1x_scale": "--scale-range 0.8,1.25 --virt-widths 768,896,1024",
        "m1x_rare": "--cw-cap 10 --dice-per-frame",
        "m1x_unfreeze": "--freeze-stages 0",
        "m1x_hires": "--in-scale 1.25"}


def miou(run: str, stop: int):
    p = paths.RUNS / "eval" / "holdout" / f"{run}_s{stop}" / "results.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())["variants"]["nominal"]["modes"]["m1"]["mIoU"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stop", type=int, default=16000)
    ap.add_argument("--min-gain", type=float, default=0.005)
    a = ap.parse_args()
    base = miou("m1_v1", a.stop)
    rows, keep = {}, []
    for run, flags in EXPS.items():
        m = miou(run, a.stop)
        gain = (m - base) if (m is not None and base is not None) else None
        rows[run] = {"mIoU": m, "gain": gain, "flags": flags}
        if gain is not None and gain > a.min_gain:
            keep.append(run)
    flags = " ".join(EXPS[r] for r in keep) or "none"
    dec = {"baseline": {"run": f"m1_v1_s{a.stop}", "mIoU": base}, "experiments": rows, "kept": keep,
           "min_gain": a.min_gain, "flags": flags}
    out = paths.RUNS / "eval" / "holdout" / "combo_decision.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dec, indent=1))
    print(f"baseline m1_v1@{a.stop}: {base}", file=sys.stderr)
    for r, v in rows.items():
        print(f"  {r:14s} mIoU {v['mIoU']}  gain {v['gain']}", file=sys.stderr)
    print(flags)


if __name__ == "__main__":
    main()
