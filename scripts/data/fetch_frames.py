#!/usr/bin/env python
"""Fetch the front-wide camera of every GT clip and pack the frames on the 10 Hz GT grid.

  python scripts/data/fetch_frames.py --workers 6 [--split eval] [--limit N] [--keep-mp4 eval]
  python scripts/data/fetch_frames.py --res 1080 --workers 4          # native-resolution ground band

Per clip: download camera/<cid>.mp4 from the private corpus, decode (HEVC 1920x1080 @30 Hz) scaled to
960x540, keep exactly the frames the GT rows use (cam_frame_idx), JPEG q=92 (eval) / 85 (train), write
<cid>.<camera>.jpk.  The mp4 is deleted afterwards (it stays banked on the Hub) unless its split is in --keep-mp4.
Idempotent: clips whose .jpk exists are skipped.  Also fetches the clip's world map (label-only).

--res 1080 writes <cid>.<camera>.b1080.jpk instead: the native 1920-pixel width, rows from BAND_TOP down (the
ground band; every row the network can be fed for any clip of either rig lies below it), JPEG q=88.  Training
clips keep every --frame-step-th GT row (consecutive 10 Hz frames are nearly identical); evaluation and the
held-out training clips keep all rows.  The header lists the GT rows kept ("gt_t") and the crop ("crop_top").
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tanitmap import paths  # noqa: E402
from tanitmap.data import corpus  # noqa: E402
from tanitmap.data.jpk import write_jpk  # noqa: E402

HOLDOUT_MOD = 50        # tanitmap.data.datasets.train_val_split: held-out training clips (model selection)

REPO = "Sayood/tanitad-v7-training-corpus"
OUT_W, OUT_H = 960, 540
SRC_W, SRC_H = 1920, 1080
BAND_TOP = 384          # first source row of the 1080 band (the network's crop starts at >= 440 for every clip)


def ffmpeg_bin() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def decode_selected(mp4: Path, keep: np.ndarray, size=(OUT_W, OUT_H), crop_top: int = 0, encode=None) -> list:
    """Decode the whole stream (sequential is fastest for HEVC) and keep the frames in `keep` (sorted, may repeat).
    size (w, h) of the output; crop_top > 0: native resolution, rows crop_top.. only (size ignored).
    encode: applied to each kept frame as soon as it is decoded (keeps JPEG bytes, not raw frames, in memory)."""
    if crop_top:
        OW, OH = SRC_W, SRC_H - crop_top
        vf = f"crop={OW}:{OH}:0:{crop_top}"
    else:
        OW, OH = size
        vf = f"scale={OW}:{OH}:flags=area"
    cmd = [ffmpeg_bin(), "-v", "error", "-threads", "3", "-i", str(mp4),
           "-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=OW * OH * 3 * 4)
    need = {}
    for j, k in enumerate(keep.tolist()):
        need.setdefault(k, []).append(j)
    out: list = [None] * len(keep)
    n = 0
    fsz = OW * OH * 3
    last = int(keep.max())
    while n <= last:
        buf = p.stdout.read(fsz)
        if len(buf) < fsz:
            break
        if n in need:
            img = np.frombuffer(buf, np.uint8).reshape(OH, OW, 3)
            if encode is not None:
                img = encode(img)
            for j in need[n]:
                out[j] = img
        n += 1
    p.stdout.close()
    p.kill()
    p.wait()
    missing = [j for j, o in enumerate(out) if o is None]
    if missing:
        raise RuntimeError(f"{mp4.name}: {len(missing)} frames missing (decoded {n}, need up to {last})")
    return out


def gt_rows(rec: corpus.ClipRecord, T: int, res: int, frame_step: int) -> np.ndarray:
    """GT rows packed for a clip: all of them, except for training clips (not held out) at --res 1080."""
    if res == 1080 and rec.split == "train" and int(rec.sha12[:6], 16) % HOLDOUT_MOD != 0:
        return np.arange(0, T, frame_step)
    return np.arange(T)


def process(rec_d: dict, keep_mp4: bool, token: str, res: int = 540, frame_step: int = 4) -> dict:
    import cv2
    from huggingface_hub import hf_hub_download

    rec = corpus.ClipRecord(**rec_d)
    dst = rec.frames_path(corpus.FRONT, "b1080" if res == 1080 else "")
    if dst.exists():
        return {"clip": rec.clip_id, "status": "skip"}
    t0 = time.time()
    local = paths.CORPUS / "camera" / f"{rec.clip_id}.mp4"
    mp4 = local if local.exists() else Path(       # kept from an earlier run (eval) or left by an interrupted one
        hf_hub_download(REPO, f"camera/{rec.clip_id}.mp4", repo_type="dataset", local_dir=str(paths.CORPUS),
                        token=token))
    try:
        hf_hub_download(REPO, f"semantic_maps/worldmap/{rec.clip_id}.worldmap.npz", repo_type="dataset",
                        local_dir=str(paths.CORPUS), token=token)
    except Exception:  # world map is optional (Mode-3 global evaluation only)
        pass
    t1 = time.time()
    z = np.load(rec.gt_path)
    fidx = z["cam_frame_idx"].astype(np.int64)
    t_us = z["t_img_us"].astype(np.int64)
    if res == 1080:
        rows = gt_rows(rec, len(fidx), res, frame_step)
        q = 88
        jpegs = decode_selected(mp4, fidx[rows], crop_top=BAND_TOP,
                                encode=lambda f: cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes())
        meta = {"width": SRC_W, "height": SRC_H - BAND_TOP, "scale": 1.0, "crop_top": BAND_TOP,
                "gt_t": rows.tolist(), "frame_idx": fidx[rows].tolist(), "t_us": t_us[rows].tolist()}
    else:
        frames = decode_selected(mp4, fidx)
        q = 92 if rec.split == "eval" else 85
        meta = {"width": OUT_W, "height": OUT_H, "scale": OUT_W / SRC_W, "frame_idx": fidx.tolist(),
                "t_us": t_us.tolist()}
        jpegs = None
    t2 = time.time()
    if jpegs is None:
        jpegs = [cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes() for f in frames]
    write_jpk(dst, jpegs, {"clip_id": rec.clip_id, "sha12": rec.sha12, "camera": corpus.FRONT,
                           "src_width": SRC_W, "src_height": SRC_H, "jpeg_quality": q, **meta})
    if not keep_mp4:
        mp4.unlink(missing_ok=True)
    return {"clip": rec.clip_id, "status": "ok", "dl_s": round(t1 - t0, 1), "dec_s": round(t2 - t1, 1),
            "enc_s": round(time.time() - t2, 1), "bytes": dst.stat().st_size, "T": len(jpegs)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--split", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--keep-mp4", default="eval", help="comma list of splits whose mp4 is kept")
    ap.add_argument("--res", type=int, default=540, choices=(540, 1080),
                    help="540: 960x540 packs (default); 1080: native-resolution ground band (.b1080.jpk)")
    ap.add_argument("--frame-step", type=int, default=4, help="--res 1080: GT-row step for training clips")
    args = ap.parse_args()
    paths.FRAMES.mkdir(parents=True, exist_ok=True)
    paths.LOGS.mkdir(parents=True, exist_ok=True)
    recs = corpus.load_index()
    if args.split:
        recs = [r for r in recs if r.split == args.split]
    # eval clips first: they gate the first evaluations
    recs = sorted(recs, key=lambda r: (r.split != "eval", r.sha12))
    if args.limit:
        recs = recs[: args.limit]
    keep = set(args.keep_mp4.split(",")) if args.keep_mp4 else set()
    token = paths.hf_token()
    log = open(paths.LOGS / ("fetch_frames_b1080.jsonl" if args.res == 1080 else "fetch_frames.jsonl"), "a")
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(process, r.__dict__, r.split in keep, token, args.res, args.frame_step): r for r in recs}
        for f in as_completed(futs):
            r = futs[f]
            try:
                res = f.result()
            except Exception as e:  # keep going; failures are logged and retried on the next run
                res = {"clip": r.clip_id, "status": "error", "err": repr(e), "tb": traceback.format_exc()[-800:]}
            done += 1
            res["n"] = done
            res["elapsed_s"] = round(time.time() - t0, 1)
            log.write(json.dumps(res) + "\n")
            log.flush()
            if res["status"] == "error":
                print(json.dumps({k: res[k] for k in res if k != "tb"}), flush=True)
            if done % 10 == 0 or done == len(recs):   # progress for the job list of the tool server (i, n, s)
                print(json.dumps({"i": done - 1, "n": len(recs), "s": round((time.time() - t0) / done, 2)}),
                      flush=True)
    print("DONE", done, round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    main()
