"""Annotation store for the labeling tool (anomalies, effects, GT errors, model errors ...).  SQLite, one table."""
from __future__ import annotations

import json
import sqlite3
import threading
import time

from .. import paths

DB = paths.RUNS / "labels.sqlite"
KINDS = ["anomaly", "gt_error", "model_error", "hallucination", "missed_element", "occlusion", "weather_light",
         "construction", "calibration_issue", "ego_motion_issue", "interesting", "other"]
_lock = threading.Lock()


def _conn():
    DB.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB)
    c.execute("""CREATE TABLE IF NOT EXISTS labels (
        id INTEGER PRIMARY KEY AUTOINCREMENT, sha12 TEXT, t_start INTEGER, t_end INTEGER, kind TEXT,
        severity INTEGER, view TEXT, geometry TEXT, classes TEXT, note TEXT, source TEXT, created REAL)""")
    return c


def add(rec: dict) -> dict:
    if rec.get("kind") not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    with _lock, _conn() as c:
        cur = c.execute("INSERT INTO labels (sha12, t_start, t_end, kind, severity, view, geometry, classes, note, "
                        "source, created) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (rec["sha12"], int(rec.get("t_start", 0)), int(rec.get("t_end", rec.get("t_start", 0))),
                         rec["kind"], int(rec.get("severity", 1)), rec.get("view", "bev"),
                         json.dumps(rec.get("geometry")), json.dumps(rec.get("classes", [])), rec.get("note", ""),
                         rec.get("source", ""), time.time()))
        return {"id": cur.lastrowid}


def update(lid: int, rec: dict) -> dict:
    fields = {k: rec[k] for k in ("t_start", "t_end", "kind", "severity", "note", "geometry", "classes") if k in rec}
    if not fields:
        return {"ok": False}
    sets, vals = [], []
    for k, v in fields.items():
        sets.append(f"{k}=?")
        vals.append(json.dumps(v) if k in ("geometry", "classes") else v)
    with _lock, _conn() as c:
        c.execute(f"UPDATE labels SET {', '.join(sets)} WHERE id=?", (*vals, int(lid)))
    return {"ok": True}


def delete(lid: int) -> dict:
    with _lock, _conn() as c:
        c.execute("DELETE FROM labels WHERE id=?", (int(lid),))
    return {"ok": True}


def query(sha12: str | None = None) -> list[dict]:
    with _conn() as c:
        c.row_factory = sqlite3.Row
        rows = c.execute("SELECT * FROM labels" + (" WHERE sha12=?" if sha12 else "") + " ORDER BY created DESC",
                         (sha12,) if sha12 else ()).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["geometry"] = json.loads(d["geometry"]) if d["geometry"] else None
        d["classes"] = json.loads(d["classes"]) if d["classes"] else []
        out.append(d)
    return out
