"""Per-clip camera rigs from the PhysicalAI-AV calibration tables (f-theta intrinsics + sensor extrinsics)."""
from __future__ import annotations

from functools import lru_cache

import torch

from .. import paths
from .cameras import CameraBatch, ftheta, quat_to_R, se3


@lru_cache(maxsize=1)
def _tables():
    import pandas as pd

    intr = pd.read_parquet(paths.CORPUS / "calibration" / "camera_intrinsics.parquet")
    extr = pd.read_parquet(paths.CORPUS / "calibration" / "sensor_extrinsics.parquet")
    return intr.set_index(["clip_id", "camera_name"]), extr.set_index(["clip_id", "sensor_name"])


def camera_for_clip(clip_id: str, camera: str) -> CameraBatch:
    """Native-resolution (1920x1080) camera of one clip; T_rig_cam from the sensor extrinsics (camera -> rig)."""
    intr, extr = _tables()
    ci = intr.loc[(clip_id, camera)]
    ce = extr.loc[(clip_id, camera)]
    R = quat_to_R(ce.qx, ce.qy, ce.qz, ce.qw)
    T = se3(R, [ce.x, ce.y, ce.z])
    fw = [ci[f"fw_poly_{k}"] for k in range(5)]
    bw = [ci[f"bw_poly_{k}"] for k in range(5)]
    return ftheta(int(ci.width), int(ci.height), float(ci.cx), float(ci.cy), fw, bw, T, name=camera)


def rig_for_clip(clip_id: str, cameras: list[str]) -> CameraBatch:
    return CameraBatch.cat([camera_for_clip(clip_id, c) for c in cameras])
