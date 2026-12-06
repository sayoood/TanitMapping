"""Evaluation suites.  A suite fixes the data (split, clips, frames), the sensor rig (recorded camera or a
deterministic virtual rig) and the odometry noise; it is reusable across solutions (Mode 1/2/3) and checkpoints.

Agnosticism variants re-render the recorded front camera exactly (intrinsics, orientation) or via the
ground-plane homography (position).  'cams3_split' replaces one 120 deg camera by three 60 deg pinholes with
gaps and overlaps; 'tele_only' is a narrow 35 deg camera the model never trained on as such.
"""
from __future__ import annotations

_ALL7 = ["camera_front_wide_120fov", "camera_cross_left_120fov", "camera_cross_right_120fov",
         "camera_rear_left_70fov", "camera_rear_right_70fov", "camera_rear_tele_30fov", "camera_front_tele_30fov"]

SUITES: dict[str, dict] = {
    # full eval split, every frame at 10 Hz, all three modes, mild odometry noise
    "core": {"split": "eval", "clip_stride": 1, "frame_stride": 1, "modes": ["m1", "m2", "m3"], "odo_noise": 1.0,
             "save_preds": True},
    # a third of the clips: used during development and for checkpoint sweeps
    "quick": {"split": "eval", "clip_stride": 3, "frame_stride": 1, "modes": ["m1", "m2", "m3"], "odo_noise": 1.0},
    # model selection / recipe experiments: the held-out TRAIN clips (never the eval split), 7 frames per clip
    "holdout": {"split": "holdout", "clip_stride": 1, "frame_stride": 30, "modes": ["m1"]},
    "holdout_scale": {"split": "holdout", "clip_stride": 1, "frame_stride": 30, "modes": ["m1"], "variants": {
        "nominal": None, "in_x1.25": {"res_scale": 1.25}, "in_x1.5": {"res_scale": 1.5}}},
    "m1_frames": {"split": "eval", "clip_stride": 1, "frame_stride": 5, "modes": ["m1"]},
    # ego-motion robustness: odometry noise sweep for the two temporal modes
    "odo_sweep": {"split": "eval", "clip_stride": 3, "frame_stride": 1, "modes": ["m2", "m3"],
                  "odo_noise_sweep": [0.0, 1.0, 3.0]},
    # real surround cameras the model never trained on: 1 / 3 / 7 recorded cameras, identical frames (all seven
    # cameras within 20 ms of the label time), all modes at 10 Hz
    "realcams": {"split": "eval", "clip_stride": 2, "frame_stride": 1, "modes": ["m1", "m2", "m3"], "odo_noise": 1.0,
                 "variants": {
        "real_1": {"real_cams": ["camera_front_wide_120fov"], "dt_cams": _ALL7, "max_dt_ms": 20.0},
        "real_3": {"real_cams": ["camera_front_wide_120fov", "camera_cross_left_120fov",
                                 "camera_cross_right_120fov"], "dt_cams": _ALL7, "max_dt_ms": 20.0},
        "real_7": {"real_cams": _ALL7, "dt_cams": _ALL7, "max_dt_ms": 20.0},
    }},
    # cross-rig: the two front-camera mounting variants of the corpus, scored separately (Mode 1, 5 Hz)
    "xrig_A": {"split": "eval", "rig": "A", "clip_stride": 1, "frame_stride": 2, "modes": ["m1"]},
    "xrig_B": {"split": "eval", "rig": "B", "clip_stride": 1, "frame_stride": 2, "modes": ["m1"]},
    # camera-agnosticism (Mode 1, 2 Hz)
    "agnostic": {"split": "eval", "clip_stride": 2, "frame_stride": 5, "modes": ["m1"], "variants": {
        "nominal": None,
        "res_0.5": {"res_scale": 0.5},
        "res_0.75": {"res_scale": 0.75},
        "res_1.33": {"res_scale": 1.333},
        "pinhole_100": {"model": "pinhole", "hfov": 100, "width": 896},
        "pinhole_70": {"model": "pinhole", "hfov": 70, "width": 768},
        "equidistant_120": {"model": "equidistant", "hfov": 120, "width": 960},
        "tele_only_35": {"model": "pinhole", "hfov": 35, "width": 768},
        "yaw_+10": {"model": "ftheta", "hfov": 110, "width": 896, "yaws": [10.0]},
        "yaw_-10": {"model": "ftheta", "hfov": 110, "width": 896, "yaws": [-10.0]},
        "pitch_+4": {"model": "ftheta", "hfov": 110, "width": 896, "pitch": 4.0},
        "pitch_-4": {"model": "ftheta", "hfov": 110, "width": 896, "pitch": -4.0},
        "roll_3": {"model": "ftheta", "hfov": 110, "width": 896, "roll": 3.0},
        "height_+0.4m": {"model": "ftheta", "hfov": 110, "width": 896, "t": [0.0, 0.0, 0.4]},
        "shift_-1m_x": {"model": "ftheta", "hfov": 110, "width": 896, "t": [-1.0, 0.0, 0.0]},
        "cams2_split": {"model": "pinhole", "hfov": 65, "width": 640, "yaws": [28.0, -28.0]},
        "cams3_split": {"model": "pinhole", "hfov": 60, "width": 640, "yaws": [42.0, 0.0, -42.0]},
    }},
}
