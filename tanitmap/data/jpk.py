"""JPEG pack (.jpk): all frames of one camera of one clip in one file, random access by frame.

Layout: b"JPK1" | uint64 header_len | header JSON (utf-8) | concatenated JPEG bytes.
The header holds per-frame byte offsets, the source frame indices, timestamps and the image size.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

MAGIC = b"JPK1"


def write_jpk(path: Path, jpegs: list[bytes], meta: dict) -> None:
    offsets = [0]
    for j in jpegs:
        offsets.append(offsets[-1] + len(j))
    header = dict(meta)
    header["offsets"] = offsets
    hb = json.dumps(header).encode()
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for j in jpegs:
            f.write(j)
    tmp.replace(path)


class JpkReader:
    def __init__(self, path: Path):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            assert f.read(4) == MAGIC, f"not a jpk: {path}"
            (n,) = struct.unpack("<Q", f.read(8))
            self.header = json.loads(f.read(n))
            self.base = 12 + n
        self.offsets = self.header["offsets"]

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def raw(self, i: int) -> bytes:
        with open(self.path, "rb") as f:
            f.seek(self.base + self.offsets[i])
            return f.read(self.offsets[i + 1] - self.offsets[i])

    def decode(self, i: int) -> np.ndarray:
        """RGB uint8 HxWx3."""
        import cv2

        buf = np.frombuffer(self.raw(i), np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return np.ascontiguousarray(bgr[:, :, ::-1])
