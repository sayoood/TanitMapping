"""Seekable HTTP file over range requests (read members of multi-GB remote zips without downloading them)."""
from __future__ import annotations

import io

import httpx


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url: str, token: str | None = None, block: int = 1 << 20):
        self.client = httpx.Client(follow_redirects=True, timeout=120,
                                   headers={"Authorization": f"Bearer {token}"} if token else {})
        r = self.client.head(url)
        r.raise_for_status()
        self.url = str(r.url)                   # resolved (CDN) URL
        self.size = int(r.headers["content-length"])
        self.pos = 0
        self.block = block
        self._cache: dict[int, bytes] = {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _get(self, a: int, b: int) -> bytes:
        for _ in range(4):
            try:
                r = self.client.get(self.url, headers={"Range": f"bytes={a}-{b - 1}"})
                if r.status_code in (200, 206):
                    return r.content
            except httpx.HTTPError:
                pass
        raise IOError(f"range read failed {a}-{b}")

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if n >= self.block:
            data = self._get(self.pos, self.pos + n)
        else:                                    # small reads (zip headers): cache aligned blocks
            out = bytearray()
            p = self.pos
            while len(out) < n:
                bi = p // self.block
                if bi not in self._cache:
                    a = bi * self.block
                    self._cache[bi] = self._get(a, min(self.size, a + self.block))
                blk = self._cache[bi]
                off = p - bi * self.block
                take = blk[off: off + n - len(out)]
                out += take
                p += len(take)
            data = bytes(out)
        self.pos += len(data)
        return data

    def readinto(self, b):
        d = self.read(len(b))
        b[: len(d)] = d
        return len(d)
