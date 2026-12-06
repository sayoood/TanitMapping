"""Clip index: joins the SAM3 GT files (keyed by sha12) with the PhysicalAI-AV clip ids, splits, rigs and calibration.

sha12 = sha256(clip_id)[:12]  (verified on the corpus manifest).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import paths

CAMERAS_PAI = [
    "camera_front_wide_120fov",
    "camera_cross_left_120fov",
    "camera_cross_right_120fov",
    "camera_rear_left_70fov",
    "camera_rear_right_70fov",
    "camera_rear_tele_30fov",
    "camera_front_tele_30fov",
]
FRONT = "camera_front_wide_120fov"


def sha12(clip_id: str) -> str:
    return hashlib.sha256(clip_id.encode()).hexdigest()[:12]


@dataclass(frozen=True)
class ClipRecord:
    sha12: str
    clip_id: str
    split: str          # train | eval
    T: int              # frames on the 10 Hz grid
    rig: str            # A | B  (front-camera mounting family)
    chunk: int

    @property
    def gt_path(self) -> Path:
        return paths.GT_DIR / f"{self.sha12}.sam3mapgt.npz"

    def frames_path(self, camera: str = FRONT, source: str = "") -> Path:
        """JPEG pack of a camera.  source "" = the 960x540 packs on the full 10 Hz grid; "b1080" = the native-
        resolution ground band (scripts/data/fetch_frames.py --res 1080)."""
        return paths.FRAMES / (f"{self.clip_id}.{camera}.{source}.jpk" if source else f"{self.clip_id}.{camera}.jpk")


@lru_cache(maxsize=1)
def load_index() -> list[ClipRecord]:
    """Build (and cache to data/index.json) the clip index of all GT clips."""
    cache = paths.DATA / "index.json"
    if cache.exists():
        rows = json.loads(cache.read_text())
        return [ClipRecord(**r) for r in rows]
    import pandas as pd

    man = {}
    for line in (paths.GT_DIR / "MANIFEST.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("status") == "PASS":
            man[r["sha12"]] = r
    sm = json.loads((paths.CORPUS / "semantic_maps" / "SEMANTIC_MAPS_MANIFEST.json").read_text())
    by_sha = {}
    for cid in list(sm["clips"].keys()) + list(sm.get("clips_flagged", {}).keys()):
        by_sha[sha12(cid)] = cid
    cy = pd.read_parquet(paths.CORPUS / "index" / "front_wide_cy.parquet").set_index("clip_id")
    c2c = pd.read_parquet(paths.CORPUS / "index" / "clip_to_chunk.parquet")
    rows = []
    for s, r in sorted(man.items()):
        cid = by_sha.get(s)
        if cid is None:
            continue
        rows.append(ClipRecord(sha12=s, clip_id=cid, split=r["split"], T=int(r["T"]),
                               rig=str(cy.loc[cid, "rig"]), chunk=int(c2c.loc[cid, "chunk"])))
    cache.write_text(json.dumps([r.__dict__ for r in rows]))
    return rows


def by_split(split: str) -> list[ClipRecord]:
    return [r for r in load_index() if r.split == split]


def get(key: str) -> ClipRecord:
    for r in load_index():
        if key in (r.sha12, r.clip_id):
            return r
    raise KeyError(key)


def load_gt(rec: ClipRecord, keys=("fine_codes", "T_world_rig", "t_img_us", "cam_frame_idx")) -> dict:
    z = np.load(rec.gt_path)
    out = {k: z[k] for k in keys}
    out["meta"] = json.loads(str(z["meta_json"]))
    return out
