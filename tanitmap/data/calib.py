"""Per-clip calibration cache (all 7 cameras), built once from the corpus parquet tables -> data/calib.json."""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np

from .. import paths


def build() -> dict:
    import pandas as pd

    from ..geometry.cameras import ftheta, quat_to_R, se3

    intr = pd.read_parquet(paths.CORPUS / "calibration" / "camera_intrinsics.parquet")
    extr = pd.read_parquet(paths.CORPUS / "calibration" / "sensor_extrinsics.parquet").set_index(["clip_id", "sensor_name"])
    out: dict = {}
    for r in intr.itertuples(index=False):
        e = extr.loc[(r.clip_id, r.camera_name)]
        T = se3(quat_to_R(e.qx, e.qy, e.qz, e.qw), [e.x, e.y, e.z])
        fw = [float(getattr(r, f"fw_poly_{k}")) for k in range(5)]
        bw = [float(getattr(r, f"bw_poly_{k}")) for k in range(5)]
        cam = ftheta(int(r.width), int(r.height), float(r.cx), float(r.cy), fw, bw, T)
        out.setdefault(r.clip_id, {})[r.camera_name] = {
            "width": int(r.width), "height": int(r.height), "cx": float(r.cx), "cy": float(r.cy),
            "fw": fw + [0.0], "bw": bw + [0.0], "max_theta": float(cam.max_theta[0]), "T": T.tolist()}
    (paths.DATA / "calib.json").write_text(json.dumps(out))
    return out


@lru_cache(maxsize=1)
def table() -> dict:
    p = paths.DATA / "calib.json"
    if not p.exists():
        return build()
    return json.loads(p.read_text())


def cam_arrays(clip_id: str, camera: str, scale: float = 1.0) -> dict:
    """Numpy camera parameters (f-theta, kind 0) at image scale `scale` (pixel-centre convention)."""
    c = table()[clip_id][camera]
    fw = np.array(c["fw"], np.float64) * scale
    k = np.arange(6)
    bw = np.array(c["bw"], np.float64) / scale ** k
    return {"kind": np.int64(0), "size": np.array([c["width"] * scale, c["height"] * scale]),
            "pp": (np.array([c["cx"], c["cy"]]) + 0.5) * scale - 0.5, "fw": fw, "bw": bw,
            "max_theta": np.float64(c["max_theta"]), "T": np.array(c["T"], np.float64)}
