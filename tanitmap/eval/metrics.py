"""Map quality metrics, evaluated at the native GT resolution (0.1 m) on cells the GT has seen.

Accumulators are additive so evaluation can stream over thousands of frames and be merged across workers.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from ..geometry.bev import CLASS_NAMES, N_CLASSES, NOT_SEEN

RANGE_BANDS = (0, 20, 40, 60, 100)   # metres ahead (x)
MAP_CLASSES = list(range(1, N_CLASSES))  # mIoU over the 7 map classes (code 0 = "seen, no map class")


def upsample_to_fine(logits02: torch.Tensor) -> torch.Tensor:
    """(B, C, 500, 300) on the GT window -> (B, C, 1000, 600)."""
    return F.interpolate(logits02.float(), scale_factor=2, mode="bilinear", align_corners=False)


class SegAccumulator:
    """Per range band confusion matrices + calibration statistics."""

    def __init__(self, n_classes: int = N_CLASSES, bands=RANGE_BANDS, n_bins: int = 15, device="cuda"):
        self.C, self.bands, self.nb = n_classes, bands, n_bins
        self.conf = torch.zeros(len(bands) - 1, n_classes, n_classes, dtype=torch.float64, device=device)
        self.ece_cnt = torch.zeros(n_bins, dtype=torch.float64, device=device)
        self.ece_conf = torch.zeros(n_bins, dtype=torch.float64, device=device)
        self.ece_acc = torch.zeros(n_bins, dtype=torch.float64, device=device)
        self.nll = 0.0
        self.brier = 0.0
        self.n = 0
        self.frames = 0

    @torch.no_grad()
    def add(self, prob_fine: torch.Tensor, codes: torch.Tensor):
        """prob_fine (B, C, 1000, 600) probabilities; codes (B, 1000, 600) uint8."""
        B, C, H, W = prob_fine.shape
        c = codes.long()
        seen = c != NOT_SEEN
        pred = prob_fine.argmax(1)
        rows = torch.arange(H, device=c.device).view(1, H, 1).expand(B, H, W)
        x = (rows.float() + 0.5) * (100.0 / H)
        for bi in range(len(self.bands) - 1):
            m = seen & (x >= self.bands[bi]) & (x < self.bands[bi + 1])
            idx = c[m] * C + pred[m]
            self.conf[bi] += torch.bincount(idx, minlength=C * C).view(C, C).double()
        p = prob_fine.permute(0, 2, 3, 1)[seen]                          # (M, C)
        t = c[seen]
        conf, pr = p.max(1)
        acc = (pr == t).double()
        b = (conf * self.nb).long().clamp(0, self.nb - 1)
        self.ece_cnt += torch.bincount(b, minlength=self.nb).double()
        self.ece_conf += torch.bincount(b, weights=conf.double(), minlength=self.nb)
        self.ece_acc += torch.bincount(b, weights=acc, minlength=self.nb)
        pt = p.gather(1, t[:, None])[:, 0].clamp_min(1e-8)
        self.nll += float(-torch.log(pt).double().sum())
        oh = F.one_hot(t, C).float()
        self.brier += float(((p - oh) ** 2).sum(1).double().sum())
        self.n += int(t.numel())
        self.frames += B

    def merge(self, o: "SegAccumulator"):
        self.conf += o.conf
        self.ece_cnt += o.ece_cnt
        self.ece_conf += o.ece_conf
        self.ece_acc += o.ece_acc
        self.nll += o.nll
        self.brier += o.brier
        self.n += o.n
        self.frames += o.frames

    @staticmethod
    def _iou(cm: torch.Tensor) -> torch.Tensor:
        tp = cm.diag()
        fp = cm.sum(0) - tp
        fn = cm.sum(1) - tp
        return tp / (tp + fp + fn).clamp_min(1)

    @staticmethod
    def _prf(cm: torch.Tensor):
        tp = cm.diag()
        prec = tp / cm.sum(0).clamp_min(1)
        rec = tp / cm.sum(1).clamp_min(1)
        f1 = 2 * prec * rec / (prec + rec).clamp_min(1e-9)
        return prec, rec, f1

    def summary(self) -> dict:
        total = self.conf.sum(0)
        iou = self._iou(total)
        present = total.sum(1) > 0
        prec, rec, f1 = self._prf(total)
        out = {
            "frames": self.frames,
            "cells": self.n,
            "mIoU": float(iou[MAP_CLASSES][present[MAP_CLASSES]].mean()),
            "mIoU_all8": float(iou[present].mean()),
            "pixel_acc": float(total.diag().sum() / total.sum().clamp_min(1)),
            "iou": {CLASS_NAMES[k]: float(iou[k]) for k in range(self.C)},
            "precision": {CLASS_NAMES[k]: float(prec[k]) for k in range(self.C)},
            "recall": {CLASS_NAMES[k]: float(rec[k]) for k in range(self.C)},
            "f1": {CLASS_NAMES[k]: float(f1[k]) for k in range(self.C)},
            "gt_share": {CLASS_NAMES[k]: float(total.sum(1)[k] / total.sum().clamp_min(1)) for k in range(self.C)},
            "ece": float((torch.abs(self.ece_acc - self.ece_conf)).sum() / max(1, self.n)),
            "nll": self.nll / max(1, self.n),
            "brier": self.brier / max(1, self.n),
            "reliability": {"conf": (self.ece_conf / self.ece_cnt.clamp_min(1)).tolist(),
                            "acc": (self.ece_acc / self.ece_cnt.clamp_min(1)).tolist(),
                            "count": self.ece_cnt.tolist()},
            "by_range": {},
        }
        for bi in range(len(self.bands) - 1):
            cm = self.conf[bi]
            i = self._iou(cm)
            pr = cm.sum(1) > 0
            out["by_range"][f"{self.bands[bi]}-{self.bands[bi + 1]}m"] = {
                "mIoU": float(i[MAP_CLASSES][pr[MAP_CLASSES]].mean()) if pr[MAP_CLASSES].any() else math.nan,
                "iou": {CLASS_NAMES[k]: float(i[k]) for k in range(self.C)},
                "cells": float(cm.sum())}
        return out


THIN_CLASSES = (2, 3, 4, 5, 6)   # lane line, crosswalk, arrow/text, non-drivable edge, hatched


class ThinF1Accumulator:
    """Tolerance F1 of the thin and small classes at 0.1 m.  A predicted cell of class k is correct if a GT cell of k
    lies within tol (square neighbourhood); a GT cell of k is found if a predicted cell of k lies within tol.  IoU
    counts a 0.15 m line drawn one cell beside its true position as a total miss although the line is usable;
    tol 0 is per-cell precision and recall."""

    def __init__(self, classes=THIN_CLASSES, tols=(0.0, 0.2, 0.4), res: float = 0.1, device="cuda"):
        self.classes, self.tols = tuple(classes), tuple(tols)
        self.rad = [int(round(t / res)) for t in self.tols]
        self.s = torch.zeros(len(self.classes), len(self.tols), 4, dtype=torch.float64, device=device)

    @torch.no_grad()
    def add(self, prob_fine: torch.Tensor, codes: torch.Tensor):
        """prob_fine (B, C, H, W) probabilities at 0.1 m; codes (B, H, W) uint8."""
        pred = prob_fine.argmax(1)
        c = codes.long()
        seen = c != NOT_SEEN
        for i, k in enumerate(self.classes):
            g = ((c == k) & seen).float()[:, None]
            p = ((pred == k) & seen).float()[:, None]
            for j, r in enumerate(self.rad):
                gd = F.max_pool2d(g, 2 * r + 1, 1, r) if r else g
                pd = F.max_pool2d(p, 2 * r + 1, 1, r) if r else p
                self.s[i, j, 0] += (p * gd).sum().double()
                self.s[i, j, 1] += p.sum().double()
                self.s[i, j, 2] += (g * pd).sum().double()
                self.s[i, j, 3] += g.sum().double()

    def merge(self, o: "ThinF1Accumulator"):
        self.s += o.s

    def summary(self) -> dict:
        out = {}
        for i, k in enumerate(self.classes):
            d = {}
            for j, t in enumerate(self.tols):
                tp_p, n_p, tp_g, n_g = (float(v) for v in self.s[i, j])
                pr, rc = tp_p / max(n_p, 1.0), tp_g / max(n_g, 1.0)
                d[f"{t:.1f}m"] = {"precision": pr, "recall": rc, "f1": 2 * pr * rc / max(pr + rc, 1e-9)}
            out[CLASS_NAMES[k]] = d
        return out


def iou_table(summary: dict) -> str:
    keys = CLASS_NAMES
    head = "| mIoU | " + " | ".join(keys) + " |"
    row = f"| {summary['mIoU']:.3f} | " + " | ".join(f"{summary['iou'][k]:.3f}" for k in keys) + " |"
    return head + "\n" + row


def to_numpy_safe(d):
    if isinstance(d, dict):
        return {k: to_numpy_safe(v) for k, v in d.items()}
    if isinstance(d, (np.floating, np.integer)):
        return d.item()
    return d
