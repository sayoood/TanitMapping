#!/usr/bin/env python
"""Fetch the other six cameras of the EVAL clips from nvidia/PhysicalAI-Autonomous-Vehicles (range reads into the
2 GB chunk zips) and pack the frames closest in time to each GT row (the front camera's t_img_us).

  python scripts/data/fetch_upstream_cams.py --workers 3 [--split eval] [--cameras a,b]

Output: data/frames/<cid>.<camera>.jpk (960x540, JPEG q90), header carries the time offset to the GT row
(|dt| is reported; frames are 30 Hz so |dt| <= ~17 ms).  Used only for evaluation (1/3/7-camera agnosticism).
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap import paths  # noqa: E402
from tanitmap.data import corpus  # noqa: E402
from tanitmap.data.httprange import HTTPRangeFile  # noqa: E402
from tanitmap.data.jpk import JpkReader, write_jpk  # noqa: E402

BASE = "https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles/resolve/main/camera/"
OTHERS = [c for c in corpus.CAMERAS_PAI if c != corpus.FRONT]
OUT_W, OUT_H = 960, 540


def decode_all(mp4: bytes, keep: list[int]) -> list[np.ndarray]:
    import imageio_ffmpeg

    with tempfile.NamedTemporaryFile(suffix=".mp4", dir=str(paths.CACHE)) as tf:
        tf.write(mp4)
        tf.flush()
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-threads", "2", "-i", tf.name,
               "-vf", f"scale={OUT_W}:{OUT_H}:flags=area", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        need = {}
        for j, k in enumerate(keep):
            need.setdefault(k, []).append(j)
        out = [None] * len(keep)
        n, fsz, last = 0, OUT_W * OUT_H * 3, max(keep)
        while n <= last:
            buf = p.stdout.read(fsz)
            if len(buf) < fsz:
                break
            if n in need:
                img = np.frombuffer(buf, np.uint8).reshape(OUT_H, OUT_W, 3)
                for j in need[n]:
                    out[j] = img
            n += 1
        p.stdout.close()
        p.kill()
        p.wait()
    if any(o is None for o in out):
        raise RuntimeError(f"decoded {n} frames, need index {last}")
    return out


def process(rec: corpus.ClipRecord, cam: str, token: str, zcache: dict) -> dict:
    import cv2
    import pandas as pd

    dst = rec.frames_path(cam)
    if dst.exists():
        return {"clip": rec.clip_id, "cam": cam, "status": "skip"}
    t0 = time.time()
    url = f"{BASE}{cam}/{cam}.chunk_{rec.chunk:04d}.zip"
    key = (cam, rec.chunk)
    if key not in zcache:
        zcache[key] = zipfile.ZipFile(HTTPRangeFile(url, token))
    z = zcache[key]
    mp4 = z.read(f"{rec.clip_id}.{cam}.mp4")
    ts = pd.read_parquet(io.BytesIO(z.read(f"{rec.clip_id}.{cam}.timestamps.parquet")))
    if b"ftyp" not in mp4[:64]:
        raise RuntimeError("not an mp4")
    t_cam = ts["timestamp"].to_numpy().astype(np.int64)
    gt = JpkReader(paths.DATA / "gtpack" / f"{rec.sha12}.gtk").header
    t_gt = np.array(gt["t_img_us"], np.int64)
    idx = np.clip(np.searchsorted(t_cam, t_gt), 1, len(t_cam) - 1)
    left = t_cam[idx - 1]
    right = t_cam[idx]
    idx = np.where(np.abs(t_gt - left) <= np.abs(right - t_gt), idx - 1, idx)
    dt = (t_cam[idx] - t_gt)
    t1 = time.time()
    frames = decode_all(mp4, idx.tolist())
    jpegs = [cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes() for f in frames]
    write_jpk(dst, jpegs, {"clip_id": rec.clip_id, "sha12": rec.sha12, "camera": cam, "width": OUT_W,
                           "height": OUT_H, "src_width": 1920, "src_height": 1080, "scale": OUT_W / 1920,
                           "frame_idx": idx.tolist(), "t_us": t_cam[idx].tolist(), "dt_to_gt_us": dt.tolist(),
                           "jpeg_quality": 90})
    return {"clip": rec.clip_id, "cam": cam, "status": "ok", "dl_s": round(t1 - t0, 1),
            "dec_s": round(time.time() - t1, 1), "max_abs_dt_ms": float(np.abs(dt).max() / 1e3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--split", default="eval")
    ap.add_argument("--cameras", default=",".join(OTHERS))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    recs = corpus.by_split(a.split)
    if a.limit:
        recs = recs[: a.limit]
    cams = a.cameras.split(",")
    token = paths.hf_token()
    log = open(paths.LOGS / "fetch_upstream.jsonl", "a")
    # one worker per camera stream keeps each worker's zip central directory cached
    tasks = [(r, c) for c in cams for r in recs]
    caches = [dict() for _ in range(a.workers)]
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(process, r, c, token, caches[i % a.workers]): (r, c) for i, (r, c) in enumerate(tasks)}
        for f in as_completed(futs):
            r, c = futs[f]
            try:
                res = f.result()
            except Exception as e:
                res = {"clip": r.clip_id, "cam": c, "status": "error", "err": repr(e)[:300],
                       "tb": traceback.format_exc()[-600:]}
            done += 1
            res["n"], res["elapsed_s"] = done, round(time.time() - t0, 1)
            log.write(json.dumps(res) + "\n")
            log.flush()
            if done % 25 == 0 or res["status"] == "error":
                print(json.dumps({k: v for k, v in res.items() if k != "tb"}), flush=True)
    print("DONE", done, round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
