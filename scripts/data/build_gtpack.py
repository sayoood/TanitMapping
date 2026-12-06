#!/usr/bin/env python
"""Repack the SAM3 GT (one compressed npz per clip) into random-access per-frame packs.

Each <sha12>.gtk holds zlib(fine_codes[t]) per frame (uint8 1000x600, 0.1 m, codes 0-7, 255 = not seen) and a
header with poses (T_world_rig), timestamps and camera frame indices.  A training sample then costs one ~1 ms
inflate instead of decompressing the whole clip (120 MB).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap import paths  # noqa: E402
from tanitmap.data import corpus  # noqa: E402
from tanitmap.data.jpk import write_jpk  # noqa: E402

GTPACK = paths.DATA / "gtpack"


def build(rec_d: dict) -> dict:
    rec = corpus.ClipRecord(**rec_d)
    dst = GTPACK / f"{rec.sha12}.gtk"
    if dst.exists():
        return {"sha12": rec.sha12, "status": "skip"}
    t0 = time.time()
    z = np.load(rec.gt_path)
    fine = z["fine_codes"]
    blobs = [zlib.compress(np.ascontiguousarray(fine[t]).tobytes(), 3) for t in range(fine.shape[0])]
    # per-frame class histogram (seen cells) for sampling statistics
    hist = np.stack([np.bincount(fine[t].ravel(), minlength=256)[[0, 1, 2, 3, 4, 5, 6, 7, 255]] for t in range(fine.shape[0])])
    write_jpk(dst, blobs, {
        "sha12": rec.sha12, "clip_id": rec.clip_id, "split": rec.split, "rig": rec.rig,
        "shape": list(fine.shape[1:]), "dtype": "uint8", "codec": "zlib",
        "T_world_rig": z["T_world_rig"].tolist(), "t_img_us": z["t_img_us"].tolist(),
        "t_query_us": z["t_query_us"].tolist(), "cam_frame_idx": z["cam_frame_idx"].tolist(),
        "class_hist": hist.tolist(),
    })
    return {"sha12": rec.sha12, "status": "ok", "s": round(time.time() - t0, 2), "bytes": dst.stat().st_size}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    GTPACK.mkdir(parents=True, exist_ok=True)
    recs = sorted(corpus.load_index(), key=lambda r: (r.split != "eval", r.sha12))
    t0 = time.time()
    tot = 0
    with ProcessPoolExecutor(args.workers) as ex:
        for i, res in enumerate(ex.map(build, [r.__dict__ for r in recs], chunksize=4)):
            tot += res.get("bytes", 0)
            if i % 200 == 0:
                print(json.dumps(res), i, round(time.time() - t0, 1), f"{tot / 1e9:.2f} GB", flush=True)
    print("DONE", len(recs), round(time.time() - t0, 1), f"{tot / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
