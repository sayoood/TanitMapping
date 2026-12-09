"""Corpus obstacle tracks (agents/obstacle_offline): the autolabelled 3D cuboids of vehicles, people, riders,
trailers, ... of a clip, moved to the camera times of its GT frames.

Each cuboid sample carries its own (LiDAR) timestamp and is given in the rig frame of that instant.  It is moved to
the world with the ego pose at its timestamp (interpolated between the 10 Hz GT poses); a track's centre is then
interpolated in the world to the camera time of each GT frame (or the nearest sample is taken when no pair brackets
it).  Users: scripts/data/build_objmask.py (image masks) and scripts/eval/lidar_label_check.py (BEV footprints)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pyarrow.parquet as pq

from .. import paths

OBST = paths.CORPUS / "agents" / "obstacle_offline"
CLASSES = ["automobile", "person", "rider", "heavy_truck", "trailer", "bus", "bicycle", "motorcycle", "other"]
MAX_GAP_US = 150_000          # interpolate between samples at most this far from the camera time
MAX_NEAREST_US = 100_000      # else take the nearest sample if it is this close
COLUMNS = ["clip_id", "timestamp_us", "track_id", "center_x", "center_y", "center_z", "size_x", "size_y", "size_z",
           "orientation_x", "orientation_y", "orientation_z", "orientation_w", "label_class"]


@lru_cache(maxsize=1)
def index():
    return pq.read_table(OBST / "index.parquet").to_pandas().set_index("clip_id")


def rows(clip_id: str):
    """The clip's cuboid rows (pandas DataFrame), or None when the clip has no obstacle file."""
    idx = index()
    if clip_id not in idx.index:
        return None
    row = idx.loc[clip_id]
    f = pq.ParquetFile(OBST / row["shard"])
    for i in range(f.num_row_groups):
        if f.metadata.row_group(i).num_rows != row["rows"]:
            continue
        t = f.read_row_group(i, columns=COLUMNS).to_pandas()
        if t["clip_id"].iloc[0] == clip_id:
            return t
    return None


def quat_R(q: np.ndarray) -> np.ndarray:
    """(N, 4) x y z w -> (N, 3, 3)."""
    x, y, z, w = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


class EgoPoses:
    """T_world_rig at any time: translation and yaw linear between the 10 Hz GT poses, roll/pitch of the nearest."""

    def __init__(self, t_us: np.ndarray, T: np.ndarray):
        self.t, self.T = np.asarray(t_us, np.float64), np.asarray(T, np.float64)
        self.yaw = np.unwrap([float(np.arctan2(m[1, 0], m[0, 0])) for m in self.T])

    def at(self, ts: np.ndarray) -> np.ndarray:
        ts = np.asarray(ts, np.float64)
        i = np.clip(np.searchsorted(self.t, ts) - 1, 0, len(self.t) - 2)
        a = np.clip((ts - self.t[i]) / (self.t[i + 1] - self.t[i]), -1.0, 2.0)[:, None]
        p = self.T[i, :3, 3] * (1 - a) + self.T[i + 1, :3, 3] * a
        dy = (self.yaw[i] * (1 - a[:, 0]) + self.yaw[i + 1] * a[:, 0]) - self.yaw[i]
        c, s = np.cos(dy), np.sin(dy)
        Rz = np.zeros((len(ts), 3, 3))
        Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = c, -s, s, c, 1
        out = np.tile(np.eye(4), (len(ts), 1, 1))
        out[:, :3, :3] = Rz @ self.T[i, :3, :3]
        out[:, :3, 3] = p
        return out


def frame_boxes(t_img_us, T_world_rig, tb) -> tuple[list[list[tuple]], int]:
    """Per GT frame, the list of world-frame boxes (centre (3,), R (3, 3), size (3,) = length, width, height,
    class index into CLASSES, ground speed m/s over +-0.5 s, NaN for a track too short to tell) at the frame's
    camera time; and the number of tracks."""
    t_img = np.asarray(t_img_us, np.float64)
    ego = EgoPoses(t_img, T_world_rig)
    ts = tb["timestamp_us"].to_numpy(np.float64)
    c_rig = tb[["center_x", "center_y", "center_z"]].to_numpy(np.float64)
    R_rig = quat_R(tb[["orientation_x", "orientation_y", "orientation_z", "orientation_w"]].to_numpy(np.float64))
    W_s = ego.at(ts)                                                     # world <- rig(ts)
    c_w = np.einsum("nij,nj->ni", W_s[:, :3, :3], c_rig) + W_s[:, :3, 3]
    R_w = W_s[:, :3, :3] @ R_rig
    size = tb[["size_x", "size_y", "size_z"]].to_numpy(np.float64)
    cls = np.array([CLASSES.index(c) if c in CLASSES else CLASSES.index("other") for c in tb["label_class"]], np.int8)
    tracks: dict = {}
    for k, tid in enumerate(tb["track_id"].to_numpy()):
        tracks.setdefault(tid, []).append(k)
    tracks = {tid: np.array(sorted(ix, key=lambda j: ts[j])) for tid, ix in tracks.items()}
    speed = np.full(len(ts), np.nan)
    for ix in tracks.values():   # ground speed per sample over +-0.5 s (box centres jitter by ~0.1 m per sample)
        tt, P = ts[ix], c_w[ix, :2]
        lo = np.searchsorted(tt, tt - 500_000)
        hi = np.searchsorted(tt, tt + 500_000, side="right") - 1
        dt = tt[hi] - tt[lo]
        v = np.linalg.norm(P[hi] - P[lo], axis=1) / np.maximum(dt, 1.0) * 1e6
        speed[ix] = np.where(dt >= 300_000, v, np.nan)
    out = []
    for t in t_img:
        boxes = []
        for ix in tracks.values():
            tt = ts[ix]
            j = np.searchsorted(tt, t)
            if 0 < j < len(tt) and tt[j] - tt[j - 1] <= 2 * MAX_GAP_US and min(t - tt[j - 1], tt[j] - t) <= MAX_GAP_US:
                a0, a1 = ix[j - 1], ix[j]
                w = (t - tt[j - 1]) / max(tt[j] - tt[j - 1], 1.0)
                c = c_w[a0] * (1 - w) + c_w[a1] * w
                k = a0 if w < 0.5 else a1
            else:
                jn = int(np.argmin(np.abs(tt - t)))
                if abs(tt[jn] - t) > MAX_NEAREST_US:
                    continue
                k = ix[jn]
                c = c_w[k]
            boxes.append((c, R_w[k], size[k], int(cls[k]), float(speed[k])))
        out.append(boxes)
    return out, len(tracks)


def footprint_rig(box, T_world_rig_t: np.ndarray) -> np.ndarray:
    """(4, 2) ground-footprint corners (x, y) of a world-frame box in the rig frame of a frame with pose T."""
    c, R, s = box[:3]
    corners = np.array([[sx * s[0] / 2, sy * s[1] / 2, 0.0] for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
    pw = corners @ R.T + c
    Tinv = np.linalg.inv(T_world_rig_t)
    return (pw @ Tinv[:3, :3].T + Tinv[:3, 3])[:, :2]
