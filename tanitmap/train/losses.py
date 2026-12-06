"""Training losses for BEV semantic maps with partial (seen-only) supervision."""
from __future__ import annotations

import torch
import torch.nn.functional as F

# inverse-sqrt-frequency class weights, clipped; refreshed from data/class_freq.json when present
DEFAULT_CLASS_W = [1.0, 0.8, 2.0, 3.0, 4.0, 2.5, 3.0, 1.0]


def map_loss(logits: torch.Tensor, cov_logit: torch.Tensor, frac: torch.Tensor, seen: torch.Tensor,
             class_w: torch.Tensor, w_dice: float = 0.5, w_cov: float = 0.2) -> dict:
    """logits (B, C, H, W) in the GT window; frac (B, C, H, W) class fractions over seen sub-cells; seen (B, 1, H, W)."""
    logits = logits.float()
    logp = F.log_softmax(logits, 1)
    s = seen[:, 0]
    w = (frac * class_w.view(1, -1, 1, 1)).sum(1)                       # per-cell weight of its target mix
    ce = -(frac * logp).sum(1)
    ce = (ce * w * s).sum() / (w * s).sum().clamp_min(1.0)
    p = logp.exp()
    sm = seen
    inter = (p * frac * sm).sum(dim=(0, 2, 3))
    den = (p * sm).sum(dim=(0, 2, 3)) + (frac * sm).sum(dim=(0, 2, 3))
    present = (frac * sm).sum(dim=(0, 2, 3)) > 1.0
    dice = 1 - (2 * inter + 1) / (den + 1)
    dice = (dice * present).sum() / present.sum().clamp_min(1)
    cov = F.binary_cross_entropy_with_logits(cov_logit.float(), seen)
    total = ce + w_dice * dice + w_cov * cov
    return {"loss": total, "ce": ce.detach(), "dice": dice.detach(), "cov": cov.detach()}
