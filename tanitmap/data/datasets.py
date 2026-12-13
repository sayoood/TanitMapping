"""Datasets: single frames (Mode 1) and frame sequences (Mode 2).  CPU side only decodes; all geometry,
rig randomisation and target building runs batched on the GPU (tanitmap.data.batch)."""
from __future__ import annotations

import random
import zlib

import numpy as np
import torch
from torch.utils.data import Dataset

from .. import paths
from . import calib, corpus
from .jpk import JpkReader

GTPACK = paths.DATA / "gtpack"


def pack_rows(path) -> list[int] | None:
    """GT rows held by a frame pack that keeps only some of them (native-resolution packs of training clips),
    None for a pack on the full 10 Hz grid."""
    return JpkReader(path).header.get("gt_t")


def pack_args(prep: dict | None) -> dict:
    """The frame sources a model was trained on (its data preparation) as dataset arguments."""
    return {k: (prep or {}).get(k) or "" for k in ("source", "second")}


class _Clip:
    """One clip: frames of one camera and the GT.  source "" = the 960x540 packs; "b1080" = the native-resolution
    ground band (1920 px wide, rows from its crop_top down; training clips keep every 4th GT row).
    second "<camera>.<pack>" (e.g. camera_front_tele_30fov.t1280): every sample also carries that camera, img2 and
    cam2_*, and has2 = 1.  A frame without it (no pack, row not kept, more than MAX_DT2_US off in time) gets a black
    image and has2 = 0; batch.prepare then marks all its pixels invalid, which is the same as not having the camera."""

    MAX_DT2_US = 20_000

    def __init__(self, rec: corpus.ClipRecord, camera: str = corpus.FRONT, source: str = "", second: str = ""):
        self.rec = rec
        self.second = second
        self._img2 = None
        self.camera = camera
        self.source = source
        self._img = None
        self._gt = None
        self._row = None

    @property
    def img(self) -> JpkReader:
        if self._img is None:
            self._img = JpkReader(self.rec.frames_path(self.camera, self.source))
            gt_t = self._img.header.get("gt_t")
            self._row = None if gt_t is None else {t: j for j, t in enumerate(gt_t)}
        return self._img

    @property
    def gt(self) -> JpkReader:
        if self._gt is None:
            self._gt = JpkReader(GTPACK / f"{self.rec.sha12}.gtk")
        return self._gt

    def rows(self) -> list[int]:
        """GT rows this clip has an image for: the full 10 Hz grid, or the rows its pack keeps."""
        self.img
        return list(range(self.rec.T)) if self._row is None else sorted(self._row)

    def codes(self, t: int) -> np.ndarray:
        h, w = self.gt.header["shape"]
        return np.frombuffer(zlib.decompress(self.gt.raw(t)), np.uint8).reshape(h, w)

    def pose(self, t: int) -> np.ndarray:
        return np.array(self.gt.header["T_world_rig"][t], np.float64)

    def sample(self, t: int) -> dict:
        h = self.img.header
        img = self.img.decode(t if self._row is None else self._row[t])
        cam = calib.cam_arrays(self.rec.clip_id, self.camera, h["scale"])
        if h.get("crop_top"):                     # band pack: the rows above crop_top are not stored
            cam["pp"] = cam["pp"] - np.array([0.0, h["crop_top"] * h["scale"]])
            cam["size"] = np.array([cam["size"][0], float(h["height"])])
        return {"img": torch.from_numpy(img).permute(2, 0, 1).contiguous(), **(self.sample2(t) if self.second else {}),
                "codes": torch.from_numpy(self.codes(t).copy()),
                "pose": torch.from_numpy(self.pose(t)),
                "t_us": torch.tensor(int(self.gt.header["t_img_us"][t])),
                **{f"cam_{k}": torch.as_tensor(v) for k, v in cam.items()}}


    SECOND_SHAPE = {"t1280": (448, 1280, 1280 / 1920)}        # rows, columns, scale of a pack

    def sample2(self, t: int) -> dict:
        camera, pack = self.second.rsplit(".", 1)
        H, W, scale = self.SECOND_SHAPE[pack]
        if self._img2 is None and (f := self.rec.frames_path(camera, pack)).exists():
            r = JpkReader(f)
            h = r.header
            assert (h["height"], h["width"]) == (H, W), f
            self._img2 = r, {g: j for j, (g, dt) in enumerate(zip(h["gt_t"], h["dt_to_gt_us"]))
                             if abs(dt) <= self.MAX_DT2_US}
        cam = calib.cam_arrays(self.rec.clip_id, camera, scale)
        img, has = np.zeros((H, W, 3), np.uint8), False
        if self._img2 is not None:
            r, row = self._img2
            cam["pp"] = cam["pp"] - np.array([0.0, r.header["crop_top"] * scale])
            if t in row:
                img, has = r.decode(row[t]), True
        cam["size"] = np.array([float(W), float(H)])
        return {"img2": torch.from_numpy(img).permute(2, 0, 1).contiguous(), "has2": torch.tensor(has),
                **{f"cam2_{k}": torch.as_tensor(v) for k, v in cam.items()}}


def available(split: str, camera: str = corpus.FRONT, source: str = "") -> list[corpus.ClipRecord]:
    return [r for r in corpus.by_split(split)
            if r.frames_path(camera, source).exists() and (GTPACK / f"{r.sha12}.gtk").exists()]


class FrameDataset(Dataset):
    """Random frames.  train: each index draws a random frame of its clip slot (stride = expected spacing)."""

    def __init__(self, split: str = "train", stride: int = 2, recs=None, random_t: bool = True,
                 frames: list[int] | None = None, source: str = "", second: str = ""):
        """second: see _Clip.  source "b1080": native-resolution band packs; a clip contributes the GT rows its pack holds (all of
        them, or those in `frames`), without the random offset (its rows are already spread over the clip)."""
        self.recs = recs if recs is not None else available(split, source=source)
        self.clips = [_Clip(r, source=source, second=second) for r in self.recs]
        self.stride, self.random_t, self.source = stride, random_t and not source, source
        self.items = []
        for ci, r in enumerate(self.recs):
            ts = frames if frames is not None else list(range(0, r.T, stride))
            if source:
                have = pack_rows(r.frames_path(corpus.FRONT, source))
                if have is not None:
                    have = set(have)
                    ts = sorted(have) if frames is None else [t for t in ts if t in have]
                elif frames is None:
                    ts = list(range(r.T))
            self.items += [(ci, t) for t in ts if t < r.T]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ci, t = self.items[i]
        c = self.clips[ci]
        if self.random_t:
            t = min(c.rec.T - 1, t + random.randrange(self.stride))
        s = c.sample(t)
        s["clip"] = ci
        s["t"] = t
        return s


class ColorFrameDataset(FrameDataset):
    """FrameDataset plus road-surface colour targets (tanitmap/data/colormap.py): rgb_t (3, 1000, 600) uint8 and
    rgb_w (1000, 600) uint8 weight, both in the GT raster convention.  Only clips with a colour mosaic."""

    def __init__(self, split: str = "train", stride: int = 2, recs=None, random_t: bool = True,
                 frames: list[int] | None = None, objmask: bool = False):
        """objmask: also return veh (H, W) uint8, the frame's object mask from the obstacle tracks
        (tanitmap/data/objmask.py; all zero for clips without one)."""
        from .colormap import has_colormap
        recs = recs if recs is not None else available(split)
        super().__init__(split, stride, [r for r in recs if has_colormap(r.sha12)], random_t, frames)
        self._mosaics: dict = {}
        self._ego: dict = {}
        self.objmask = objmask

    def __getitem__(self, i):
        from .colormap import ColorMosaic, target_weight
        s = super().__getitem__(i)
        sha = self.recs[s["clip"]].sha12
        mo = self._mosaics.get(sha)
        if mo is None:
            if len(self._mosaics) >= 3:                       # small per-worker cache of decoded mosaics
                self._mosaics.pop(next(iter(self._mosaics)))
            mo = self._mosaics[sha] = ColorMosaic(sha)
        rgb, conf, dmax = mo.window(s["pose"].numpy())
        s["rgb_t"] = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
        s["rgb_w"] = torch.from_numpy(target_weight(conf, dmax, s["codes"].numpy()))
        s["ego"] = torch.from_numpy(self.ego(s["clip"], tuple(s["img"].shape[-2:])))
        if self.objmask:
            from . import objmask
            h = self.clips[s["clip"]].img.header
            s["veh"] = torch.from_numpy(objmask.rasterise(objmask.load(sha), s["t"], tuple(s["img"].shape[-2:]),
                                                          h["scale"], h.get("crop_top") or 0))
        return s

    def ego(self, ci: int, size: tuple[int, int]) -> np.ndarray:
        """(H, W) uint8 ego-body mask of the clip's front camera (tanitmap/data/egomask.py), cached per worker."""
        from .egomask import ego_mask
        sha = self.recs[ci].sha12
        if sha not in self._ego:
            self._ego[sha] = ego_mask(self.recs[ci], size).astype(np.uint8)
        return self._ego[sha]


def train_val_split(recs: list[corpus.ClipRecord], val_mod: int = 50):
    """Deterministic hold-out of ~2 % of the TRAIN clips (by sha12) for model selection: the eval split is reserved
    for reporting and never used to pick checkpoints.  Stable while frames are still arriving."""
    val = [r for r in recs if int(r.sha12[:6], 16) % val_mod == 0]
    tr = [r for r in recs if int(r.sha12[:6], 16) % val_mod != 0]
    return tr, val


def available_multicam(split: str, cameras: list[str]) -> list[corpus.ClipRecord]:
    return [r for r in available(split) if all(r.frames_path(c).exists() for c in cameras)]


class MultiCamFrameDataset(Dataset):
    """Real multi-camera frames of one clip (evaluation only).

    Every camera pack holds one frame per GT row, the frame closest in time (header 'dt_to_gt_us'; the front
    camera defines the GT time, dt = 0).  Frames where any camera in `dt_cameras` is more than `max_dt_ms` off
    are dropped, so 1/3/7-camera variants are scored on the same frames.
    Sample: img (N, 3, H, W) uint8, cam_* stacked (N, ...), codes, pose, t_us, max_dt_us."""

    def __init__(self, rec: corpus.ClipRecord, cameras: list[str], frames: list[int] | None = None,
                 dt_cameras: list[str] | None = None, max_dt_ms: float = 20.0):
        self.rec, self.cameras = rec, list(cameras)
        self.clips = {c: _Clip(rec, c) for c in set(self.cameras) | set(dt_cameras or [])}
        dts = []
        for c in (dt_cameras or self.cameras):
            h = self.clips[c].img.header
            dts.append(np.abs(np.asarray(h.get("dt_to_gt_us", [0] * rec.T), np.float64)))
        self.max_dt = np.max(np.stack(dts), 0) if dts else np.zeros(rec.T)
        ts = frames if frames is not None else list(range(rec.T))
        self.frames = [t for t in ts if t < len(self.max_dt) and self.max_dt[t] <= max_dt_ms * 1e3]
        self.gt = self.clips[self.cameras[0]]

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        t = self.frames[i]
        imgs, cams = [], []
        for c in self.cameras:
            cl = self.clips[c]
            imgs.append(torch.from_numpy(cl.img.decode(t)).permute(2, 0, 1).contiguous())
            cams.append(calib.cam_arrays(self.rec.clip_id, c, cl.img.header["scale"]))
        out = {"img": torch.stack(imgs), "codes": torch.from_numpy(self.gt.codes(t).copy()),
               "pose": torch.from_numpy(self.gt.pose(t)), "t_us": torch.tensor(int(self.gt.gt.header["t_img_us"][t])),
               "max_dt_us": torch.tensor(float(self.max_dt[t])), "t": t, "clip": 0}
        for k in cams[0]:
            out[f"cam_{k}"] = torch.stack([torch.as_tensor(cm[k]) for cm in cams])
        return out


class SequenceDataset(Dataset):
    """Windows of L frames with a frame step drawn from `steps`, counted in the rows the pack holds (10 Hz grid:
    step 1 = 0.1 s; source "b1080", every 4th row of a training clip: step 1 = 0.4 s)."""

    def __init__(self, split: str = "train", length: int = 6, steps=(1, 2, 3), recs=None, windows_per_clip: int = 20,
                 deterministic: bool = False, source: str = "", second: str = ""):
        self.recs = recs if recs is not None else available(split, source=source)
        self.clips = [_Clip(r, source=source, second=second) for r in self.recs]
        self.L, self.steps, self.wpc, self.det = length, steps, windows_per_clip, deterministic

    def __len__(self):
        return len(self.clips) * self.wpc

    def __getitem__(self, i):
        ci, w = divmod(i, self.wpc)
        c = self.clips[ci]
        rng = random.Random(i) if self.det else random
        step = rng.choice(self.steps)
        rows = c.rows()
        span = (self.L - 1) * step
        j0 = rng.randrange(0, max(1, len(rows) - span))
        t0 = rows[j0]
        frames = [c.sample(rows[min(len(rows) - 1, j0 + k * step)]) for k in range(self.L)]
        out = {k: torch.stack([f[k] for f in frames]) for k in frames[0]}
        out["clip"] = ci
        out["t0"] = t0
        out["step"] = step
        return out


class GTFrameDataset(Dataset):
    """Ground-truth maps only (Stage 0 map prior): no images, so it is cheap and uses every clip and frame."""

    def __init__(self, split: str = "train", stride: int = 2, part: str = "all"):
        """part: 'all' clips of the split, or (for split='train') 'train' / 'val' = the train_val_split halves, so
        the prior never sees the clips Mode 1/2 hold out for model selection."""
        self.recs = [r for r in corpus.by_split(split) if (GTPACK / f"{r.sha12}.gtk").exists()]
        if part != "all":
            tr, va = train_val_split(self.recs)
            self.recs = tr if part == "train" else va
        self.clips = [_Clip(r) for r in self.recs]
        self.items = [(ci, t) for ci, r in enumerate(self.recs) for t in range(0, r.T, stride)]
        self.stride = stride

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ci, t = self.items[i]
        c = self.clips[ci]
        t = min(c.rec.T - 1, t + random.randrange(self.stride))
        return {"codes": torch.from_numpy(c.codes(t).copy())}
