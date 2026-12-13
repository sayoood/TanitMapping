#!/usr/bin/env python
"""Fetch the other six cameras of the EVAL clips from nvidia/PhysicalAI-Autonomous-Vehicles (range reads into the
2 GB chunk zips) and pack the frames closest in time to each GT row (the front camera's t_img_us).

  python scripts/data/fetch_upstream_cams.py --workers 3 [--split eval] [--cameras a,b]

Output: data/frames/<cid>.<camera>.jpk (960x540, JPEG q90), header carries the time offset to the GT row
(|dt| is reported; frames are 30 Hz so |dt| <= ~17 ms).  Used only for evaluation (1/3/7-camera agnosticism).

  python scripts/data/fetch_upstream_cams.py --pack t1280 --split all --cameras camera_front_tele_30fov --workers 6

--pack t1280 writes <cid>.<camera>.t1280.jpk instead, the training source of the front tele camera: 1280 px wide, only
the source rows the network's ground band can use (they start at the clip's band top, data/batch.py crop_real), JPEG q88.  Training clips keep every 4th GT row, the same rows as the native band packs of
the wide camera (fetch_frames.py --res 1080); evaluation and held-out training clips keep all rows.  Evaluation and
held-out clips come first.  Only the clips' own videos are read from the chunk archives, and they are not kept.  The run
stops when less than --min-free-gb would stay free on the disk.  Idempotent: existing packs are skipped.
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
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
PACK_W, PACK_ROWS, PACK_STEP = 1280, 672, 4      # --pack t1280: 672 source rows -> 1280 x 448
HOLDOUT_MOD = 50                                 # tanitmap.data.datasets.train_val_split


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


def nearest(t_cam: np.ndarray, t_gt: np.ndarray) -> np.ndarray:
    """Index of the camera frame closest in time to every GT row."""
    i = np.clip(np.searchsorted(t_cam, t_gt), 1, len(t_cam) - 1)
    return np.where(np.abs(t_gt - t_cam[i - 1]) <= np.abs(t_cam[i] - t_gt), i - 1, i)


def band_top(clip_id: str, cam: str) -> int:
    """First source row of the pack: the top of the clip's ground band, with a margin."""
    import torch
    from tanitmap.data import calib
    from tanitmap.geometry.virtual import roi_top

    rig = {k: torch.as_tensor(np.asarray(v))[None, None] for k, v in calib.cam_arrays(clip_id, cam, 1.0).items()}
    rig = {k: (v.long() if k == "kind" else v.double()) for k, v in rig.items()}
    return int(np.clip(round(float(roi_top(rig)[0, 0])) - 16, 0, 1080 - PACK_ROWS))


def decode_pack(mp4: bytes, keep: list[int], top: int) -> tuple[list[bytes], tuple[int, int]]:
    """Frames `keep` (sorted) of the video as JPEG bytes: PACK_ROWS source rows from `top`, scaled to PACK_W."""
    import cv2
    import imageio_ffmpeg

    H = PACK_ROWS * PACK_W // 1920
    out: dict[int, bytes] = {}
    need = set(keep)
    with tempfile.NamedTemporaryFile(suffix=".mp4", dir=str(paths.CACHE)) as tf:
        tf.write(mp4)
        tf.flush()
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-threads", "2", "-i", tf.name, "-vf",
                              f"crop=1920:{PACK_ROWS}:0:{top},scale={PACK_W}:{H}:flags=area", "-f", "rawvideo",
                              "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, bufsize=PACK_W * H * 3 * 2)
        fsz, n, last = PACK_W * H * 3, 0, max(keep)
        while n <= last:
            buf = p.stdout.read(fsz)
            if len(buf) < fsz:
                break
            if n in need:
                im = np.frombuffer(buf, np.uint8).reshape(H, PACK_W, 3)
                out[n] = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
            n += 1
        p.stdout.close()
        p.kill()
        p.wait()
    if len(out) != len(need):
        raise RuntimeError(f"decoded {n} frames, need index {last}")
    return [out[k] for k in keep], (PACK_W, H)


def process_chunk(recs: list, cam: str, token: str, min_free: float) -> list[dict]:
    """All wanted clips of one 2 GB chunk archive (its directory is read once) -> one result row per clip."""
    import pandas as pd

    todo = [r for r in recs if not r.frames_path(cam, "t1280").exists()]
    res = [{"clip": r.clip_id, "cam": cam, "status": "skip"} for r in recs if r not in todo]
    z = None
    for rec in todo:
        t0 = time.time()
        try:
            if shutil.disk_usage(paths.FRAMES).free < min_free * 1e9:
                raise RuntimeError("disk low: stopped")
            if z is None:
                z = zipfile.ZipFile(HTTPRangeFile(f"{BASE}{cam}/{cam}.chunk_{rec.chunk:04d}.zip", token))
            mp4 = z.read(f"{rec.clip_id}.{cam}.mp4")
            if b"ftyp" not in mp4[:64]:
                raise RuntimeError("not an mp4")
            t_cam = pd.read_parquet(io.BytesIO(z.read(f"{rec.clip_id}.{cam}.timestamps.parquet")))["timestamp"]
            t_cam = t_cam.to_numpy().astype(np.int64)
            t_gt = np.array(JpkReader(paths.DATA / "gtpack" / f"{rec.sha12}.gtk").header["t_img_us"], np.int64)
            thin = rec.split == "train" and int(rec.sha12[:6], 16) % HOLDOUT_MOD != 0
            rows = np.arange(0, len(t_gt), PACK_STEP if thin else 1)
            idx = nearest(t_cam, t_gt[rows])
            t1 = time.time()
            top = band_top(rec.clip_id, cam)
            jpegs, (W, H) = decode_pack(mp4, idx.tolist(), top)
            dt = t_cam[idx] - t_gt[rows]
            write_jpk(rec.frames_path(cam, "t1280"), jpegs,
                      {"clip_id": rec.clip_id, "sha12": rec.sha12, "camera": cam, "width": W, "height": H,
                       "src_width": 1920, "src_height": 1080, "scale": W / 1920, "crop_top": top,
                       "gt_t": rows.tolist(), "frame_idx": idx.tolist(), "t_us": t_cam[idx].tolist(),
                       "dt_to_gt_us": dt.tolist(), "jpeg_quality": 88})
            res.append({"clip": rec.clip_id, "cam": cam, "status": "ok", "dl_s": round(t1 - t0, 1),
                        "dec_s": round(time.time() - t1, 1), "mp4_MB": round(len(mp4) / 1e6, 1),
                        "MB": round(sum(map(len, jpegs)) / 1e6, 1), "max_abs_dt_ms": float(np.abs(dt).max() / 1e3)})
        except Exception as e:
            res.append({"clip": rec.clip_id, "cam": cam, "status": "error", "err": repr(e)[:300],
                        "tb": traceback.format_exc()[-600:]})
            if "disk low" in repr(e):
                break
    return res


def main_pack(a):
    recs = corpus.load_index() if a.split == "all" else corpus.by_split(a.split)

    def prio(r):
        return 0 if r.split == "eval" else 1 if int(r.sha12[:6], 16) % HOLDOUT_MOD == 0 else 2
    token = paths.hf_token()
    log = open(paths.LOGS / "fetch_t1280.jsonl", "a")
    t0, n, got, kept, err = time.time(), 0, 0.0, 0.0, 0
    for cam in a.cameras.split(","):
        jobs: dict = {}
        for r in recs:
            jobs.setdefault((prio(r), r.chunk), []).append(r)
        jobs = [jobs[k] for k in sorted(jobs, key=lambda k: (k[0], (k[1] * 7919) % 10007))]      # spread over chunks
        jobs = jobs[: a.limit] if a.limit else jobs
        total = sum(map(len, jobs))
        with ThreadPoolExecutor(a.workers) as ex:
            for f in as_completed([ex.submit(process_chunk, j, cam, token, a.min_free_gb) for j in jobs]):
                for res in f.result():
                    n += 1
                    got += res.get("mp4_MB", 0) / 1e3
                    kept += res.get("MB", 0) / 1e3
                    err += res["status"] == "error"
                    res["n"], res["elapsed_s"] = n, round(time.time() - t0, 1)
                    log.write(json.dumps(res) + "\n")
                    if res["status"] == "error":
                        print(json.dumps({k: v for k, v in res.items() if k != "tb"}), flush=True)
                    if n % 50 == 0 or n == total:
                        print(json.dumps({"i": n - 1, "n": total, "s": round((time.time() - t0) / n, 2), "read_GB": round(got, 1),
                                          "kept_GB": round(kept, 1), "errors": err}), flush=True)
                log.flush()
    print("DONE", n, "errors", err, round(time.time() - t0, 1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", choices=["", "t1280"], default="")
    ap.add_argument("--min-free-gb", type=float, default=25.0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--split", default="eval")
    ap.add_argument("--cameras", default=",".join(OTHERS))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.pack:
        return main_pack(a)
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
