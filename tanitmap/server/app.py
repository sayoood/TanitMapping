"""TanitMapping tool server (FastAPI).  Run on thor3:

    ../../venv/bin/python -m tanitmap.server.app --port 8790

Serves the front end (frontend/dist) and a JSON/PNG API.  Class rasters are sent as single-channel PNGs of class
codes (0..7, 255 = unseen) so the browser can colour, blend and diff them freely.
"""
from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .. import paths
from ..data import corpus
from ..eval.suites import SUITES
from ..geometry.bev import CLASS_COLORS, CLASS_NAMES
from . import data_api as D
from . import jobs as J
from . import labels as L
from .media_catalog import CATEGORIES, CLIPS, RUNS, describe

app = FastAPI(title="TanitMapping")
app.add_middleware(GZipMiddleware, minimum_size=2000)
REPO = Path(__file__).resolve().parents[2]


def _png(a) -> Response:
    return Response(D.png(a), media_type="image/png", headers={"Cache-Control": "max-age=3600"})


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode()


# ---------------------------------------------------------------------------- meta / status
@app.get("/api/meta")
def meta():
    return {"classes": CLASS_NAMES, "colors": CLASS_COLORS, "unseen": 255,
            "gt_grid": {"res": 0.1, "x_max": 100, "y_half": 30, "rows": 1000, "cols": 600,
                        "convention": "row 0 = x 0 (nearest), col 0 = y -30 (RIGHT); +x forward, +y left"},
            "pred_grid": {"res": 0.2, "rows": 500, "cols": 300}, "suites": list(SUITES), "label_kinds": L.KINDS,
            "job_types": {k: v["desc"] for k, v in J.JOB_TYPES.items()}}


@app.get("/api/status")
def status():
    du = shutil.disk_usage(str(paths.ROOT))
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":")
        if k in ("MemTotal", "MemAvailable", "MemFree", "Cached"):
            mem[k] = int(v.split()[0]) / 1e6
    gpu = None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu,power.draw",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        u = [x.strip() for x in out.strip().split(",")]
        gpu = {"util": float(u[0]) if u[0] not in ("[N/A]", "") else None}
    except Exception:
        pass
    try:
        freq = int(Path("/sys/class/devfreq/gpu-gpc-0/cur_freq").read_text()) / 1e6
    except Exception:
        freq = None
    n_frames = len([f for f in paths.FRAMES.glob("*.jpk") if ".b1080." not in f.name]) if paths.FRAMES.exists() else 0
    return {"time": time.time(), "disk_free_GB": du.free / 1e9, "disk_total_GB": du.total / 1e9, "mem_GB": mem,
            "gpu": gpu, "gpu_mhz": freq, "load": Path("/proc/loadavg").read_text().split()[:3],
            "frames_clips": n_frames, "gt_clips": len(corpus.load_index())}


# ---------------------------------------------------------------------------- clips / frames
@app.get("/api/clips")
def clips(split: str = "eval", only_frames: bool = True, limit: int = 5000):
    rows = []
    for r in corpus.load_index():
        if split != "all" and r.split != split:
            continue
        hf = r.frames_path().exists()
        if only_frames and not hf:
            continue
        rows.append({"sha12": r.sha12, "clip_id": r.clip_id, "split": r.split, "rig": r.rig, "T": r.T,
                     "has_frames": hf})
    # attach latest per-clip scores from the newest 'core' (or 'quick') eval
    scores = {}
    for suite in ("quick", "core"):
        for res in sorted((paths.RUNS / "eval" / suite).glob("*/results.json"), key=lambda p: p.stat().st_mtime):
            try:
                rr = json.loads(res.read_text())
                for row in rr["variants"]["nominal"]["per_clip"]:
                    scores[row["sha12"]] = {m: row[m]["mIoU"] for m in rr["modes"] if m in row}
            except Exception:
                pass
    for row in rows:
        row["scores"] = scores.get(row["sha12"], {})
    return rows[:limit]


@app.get("/api/clip/{sha12}")
def clip(sha12: str):
    try:
        return D.clip_meta(sha12)
    except KeyError:
        raise HTTPException(404)


@app.get("/api/clip/{sha12}/poses")
def clip_poses(sha12: str):
    return D.poses(sha12)


@app.get("/api/clip/{sha12}/camera")
def clip_camera(sha12: str):
    """Front-camera f-theta model at the served frame resolution (read-only; used for BEV -> camera overlays)."""
    from ..data import calib

    try:
        c = calib.cam_arrays(D.rec(sha12).clip_id, corpus.FRONT, D.jpk(sha12).header["scale"])
    except (KeyError, FileNotFoundError):
        raise HTTPException(404)
    return {"size": c["size"].tolist(), "pp": c["pp"].tolist(), "fw": c["fw"].tolist(), "bw": c["bw"].tolist(),
            "max_theta": float(c["max_theta"]), "T_rig_cam": c["T"].tolist()}


@app.get("/api/clip/{sha12}/frame/{t}/image.jpg")
def frame_image(sha12: str, t: int):
    return Response(D.frame_jpeg(sha12, t), media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})


@app.get("/api/clip/{sha12}/frame/{t}/gt.png")
def frame_gt(sha12: str, t: int):
    return _png(D.codes(sha12, t))


@app.get("/api/clip/{sha12}/frame/{t}/ortho.png")
def frame_ortho(sha12: str, t: int):
    rgba = D.ortho_frame(sha12, t)
    return _png(rgba[..., [2, 1, 0, 3]])


@app.get("/api/clip/{sha12}/frame/{t}/pred.png")
def frame_pred(sha12: str, t: int, src: str = Query(...), mode: str = "m1", what: str = "cls"):
    r = D.pred(src, sha12, mode, t)
    if r is None:
        raise HTTPException(404, "no saved prediction for this source/mode/clip")
    return _png(r[0] if what == "cls" else r[1])


@app.get("/api/clip/{sha12}/frame_iou")
def frame_iou(sha12: str, src: str):
    return D.per_frame_iou(src, sha12)


@app.get("/api/clip/{sha12}/mosaic.png")
def mosaic(sha12: str):
    D.world_mosaic(sha12)
    return FileResponse(D.CACHE / "mosaic" / f"{sha12}.png", media_type="image/png")


@app.get("/api/clip/{sha12}/mosaic.json")
def mosaic_geo(sha12: str):
    return D.world_mosaic(sha12)[1]


@app.get("/api/clip/{sha12}/worldmap_gt.png")
def worldmap_png(sha12: str):
    r = D.gt_worldmap(sha12)
    if r is None:
        raise HTTPException(404)
    return _png(r[0])


@app.get("/api/clip/{sha12}/worldmap_gt.json")
def worldmap_json(sha12: str):
    r = D.gt_worldmap(sha12)
    if r is None:
        raise HTTPException(404)
    return r[1]


# ---------------------------------------------------------------------------- predictions / eval
@app.get("/api/pred_sources")
def pred_sources():
    return D.pred_sources()


@app.get("/api/eval/registry")
def eval_registry():
    p = paths.RUNS / "eval" / "registry.jsonl"
    if not p.exists():
        return []
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    return [r for r in rows if Path(r.get("dir", "")).exists()]        # hide entries whose results were removed


@app.get("/api/eval/result")
def eval_result(suite: str, solution: str):
    p = paths.RUNS / "eval" / J._name(suite) / J._name(solution) / "results.json"
    if not p.exists():
        raise HTTPException(404)
    r = json.loads(p.read_text())
    for v in r.get("variants", {}).values():
        v.pop("per_clip", None) if len(json.dumps(v.get("per_clip", []))) > 2_000_000 else None
    return r


@app.get("/api/latency")
def latency():
    out = []
    for p in sorted((paths.RUNS / "eval" / "latency").glob("*.json")):
        out.append(json.loads(p.read_text()))
    return out


# ---------------------------------------------------------------------------- training runs / jobs
@app.get("/api/runs")
def runs():
    return J.runs()


@app.get("/api/runs/{name}/log")
def run_log(name: str, tail: int = 4000):
    return J.run_log(name, tail)


@app.get("/api/jobs")
def jobs():
    return J.status()


@app.post("/api/jobs")
def start_job(body: dict = Body(...)):
    try:
        return J.start(body["type"], body.get("args", {}))
    except (KeyError, ValueError) as e:
        raise HTTPException(400, str(e))


@app.post("/api/jobs/{jid}/stop")
def stop_job(jid: str):
    return J.stop(jid)


@app.get("/api/checkpoints")
def checkpoints():
    from .infer import list_checkpoints

    return list_checkpoints()


# ---------------------------------------------------------------------------- labels
@app.get("/api/labels")
def labels(sha12: str | None = None):
    return L.query(sha12)


@app.post("/api/labels")
def add_label(body: dict = Body(...)):
    try:
        return L.add(body)
    except (KeyError, ValueError) as e:
        raise HTTPException(400, str(e))


@app.put("/api/labels/{lid}")
def upd_label(lid: int, body: dict = Body(...)):
    return L.update(lid, body)


@app.delete("/api/labels/{lid}")
def del_label(lid: int):
    return L.delete(lid)


@app.get("/api/labels/export")
def export_labels():
    return JSONResponse(L.query(), headers={"Content-Disposition": "attachment; filename=tanitmap_labels.json"})


# ---------------------------------------------------------------------------- live inference (Agnostic Lab)
@app.post("/api/infer")
def infer(body: dict = Body(...)):
    from .infer import infer as run_infer

    try:
        r = run_infer(body["sha12"], int(body["t"]), body["ckpt"], body.get("rig"))
    except (KeyError, ValueError) as e:
        raise HTTPException(400, str(e))
    return {"cls_png": _b64(D.png(r["cls"])), "conf_png": _b64(D.png(r["conf"])),
            "cams": [{"raw": _b64(c["raw"]), "overlay": _b64(c["overlay"])} for c in r["cams"]],
            "ms": r["ms"], "iou": r["iou"], "mIoU": r["mIoU"], "rig": r["rig"], "kind": r["kind"],
            "image_hw": r["image_hw"], "n_cams": r["n_cams"]}


# ---------------------------------------------------------------------------- media / paper
@app.get("/api/media")
def media():
    items = []
    for p in paths.MEDIA.rglob("*"):
        if p.suffix.lower() in (".mp4", ".png", ".jpg", ".pdf", ".gif", ".webm"):
            st = p.stat()
            rel = p.relative_to(paths.MEDIA).as_posix()
            items.append({"path": rel, "bytes": st.st_size, "mtime": st.st_mtime, **describe(rel)})
    items.sort(key=lambda m: m["path"])
    return {"categories": CATEGORIES, "items": items, "clips": CLIPS, "runs": RUNS}


DOCS = {   # fixed ids only: never a path from the request
    "modes": ("docs/MODES.md", "How the maps are made: modes", "What Mode 1, 2 and 3 do and how the colour maps are made."),
    "report": ("private/technical_report.md", "Technical report", "Full technical report (stays on the server)."),
    "review": ("docs/REVIEW.md", "Review log", "Review rounds and what was changed after each."),
}


@app.get("/api/docs")
def docs_list():
    return [{"id": k, "title": t, "desc": d} for k, (rel, t, d) in DOCS.items() if (REPO / rel).is_file()]


@app.get("/api/docs/{doc_id}")
def docs_get(doc_id: str):
    if doc_id not in DOCS or not (REPO / DOCS[doc_id][0]).is_file():
        raise HTTPException(404)
    return Response((REPO / DOCS[doc_id][0]).read_text(encoding="utf-8"), media_type="text/markdown; charset=utf-8",
                    headers={"Cache-Control": "no-cache"})


@app.get("/api/paper")
def paper():
    p = REPO / "paper" / "build" / "main.pdf"
    if not p.is_file():
        raise HTTPException(404, "paper not built")
    return FileResponse(p, media_type="application/pdf", headers={"Cache-Control": "no-cache", "Content-Disposition": "inline"})


if paths.MEDIA.exists():
    app.mount("/media", StaticFiles(directory=str(paths.MEDIA)), name="media")
dist = REPO / "frontend" / "dist"
if dist.exists():
    app.mount("/", StaticFiles(directory=str(dist), html=True), name="ui")


def main():
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--host", default="0.0.0.0")
    a = ap.parse_args()
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
