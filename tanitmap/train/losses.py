"""Training losses for BEV semantic maps with partial (seen-only) supervision."""
from __future__ import annotations

import torch
import torch.nn.functional as F

# inverse-sqrt-frequency class weights, clipped; refreshed from data/class_freq.json when present
DEFAULT_CLASS_W = [1.0, 0.8, 2.0, 3.0, 4.0, 2.5, 3.0, 1.0]


THIN = (2, 3, 4, 5, 6)      # lane line, crosswalk, arrow/text, non-drivable edge, hatched


def thin_f1_loss(logits: torch.Tensor, frac: torch.Tensor, seen: torch.Tensor, classes=THIN, tol: int = 1):
    """1 - soft F1 of the thin and small classes with a tolerance of `tol` cells (0.2 m cells), averaged over the
    classes present in the batch.  Recall: a labelled cell is found if the class probability within tol is high
    (max-pooled prediction); precision: a predicted cell is right if a labelled cell lies within tol (max-pooled
    label).  Cross-entropy and plain Dice punish a line drawn one cell beside its label as hard as a missing line,
    and a 0.15 m line fills only part of a 0.2 m cell, so the model hedged towards drivable (lane recall 0.42 at
    0.72 precision); this term pays for drawing the line.  Same definition as ThinF1Accumulator."""
    idx = list(classes)
    s = seen.float()
    p = torch.softmax(logits.float(), 1)[:, idx] * s
    g = frac[:, idx].float() * s
    k = 2 * tol + 1
    rec = (F.max_pool2d(p, k, 1, tol) * g).sum((0, 2, 3)) / g.sum((0, 2, 3)).clamp_min(1e-6)
    prec = (p * F.max_pool2d(g, k, 1, tol)).sum((0, 2, 3)) / p.sum((0, 2, 3)).clamp_min(1e-6)
    f1 = 2 * rec * prec / (rec + prec).clamp_min(1e-6)
    present = (g.sum((0, 2, 3)) > 1.0).float()
    return ((1 - f1) * present).sum() / present.sum().clamp_min(1.0)


def map_loss(logits: torch.Tensor, cov_logit: torch.Tensor, frac: torch.Tensor, seen: torch.Tensor,
             class_w: torch.Tensor, w_dice: float = 0.5, w_cov: float = 0.2, dice_per_frame: bool = False,
             w_thin: float = 0.0) -> dict:
    """logits (B, C, H, W) in the GT window; frac (B, C, H, W) class fractions over seen sub-cells; seen (B, 1, H, W).
    dice_per_frame: soft Dice per (frame, class present in that frame), averaged, instead of over the whole batch
    (a rare class in one frame then counts as much as a frequent one)."""
    logits = logits.float()
    logp = F.log_softmax(logits, 1)
    s = seen[:, 0]
    w = (frac * class_w.view(1, -1, 1, 1)).sum(1)                       # per-cell weight of its target mix
    ce = -(frac * logp).sum(1)
    ce = (ce * w * s).sum() / (w * s).sum().clamp_min(1.0)
    p = logp.exp()
    sm = seen
    dims = (2, 3) if dice_per_frame else (0, 2, 3)
    inter = (p * frac * sm).sum(dim=dims)
    den = (p * sm).sum(dim=dims) + (frac * sm).sum(dim=dims)
    present = (frac * sm).sum(dim=dims) > 1.0
    dice = 1 - (2 * inter + 1) / (den + 1)
    dice = (dice * present).sum() / present.sum().clamp_min(1)
    cov = F.binary_cross_entropy_with_logits(cov_logit.float(), seen)
    total = ce + w_dice * dice + w_cov * cov
    out = {"ce": ce.detach(), "dice": dice.detach(), "cov": cov.detach()}
    if w_thin > 0:
        thin = thin_f1_loss(logits, frac, seen)
        total = total + w_thin * thin
        out["thin"] = thin.detach()
    out["loss"] = total
    return out
