"""Distance blend of a single-frame map and a recurrent map (one Mode-1 and one Mode-2 checkpoint).

The recurrent map has the advantage where earlier frames saw a cell from close by, the single-frame map where only
far views exist.  Both run on the same frame; their class probabilities are mixed with a weight that depends only on
the distance x ahead of the car:

  p(x) = w(x) p_recurrent + (1 - w(x)) p_single,   w(x) = w_far + (w_near - w_far) ramp((x_switch - x) / width)

ramp is linear from 0 to 1 over `width` metres centred on x_switch.  Each model has its own temperature, because the
mix is only meaningful between comparable confidences.  The recurrent model's memory never sees the blend, so its
state and motion correction are unchanged.

`BlendMapper.step` has the signature of `TemporalMapper.step`; its logits are log p, so softmax returns the mix.
Checkpoints are written by scripts/eval/fit_blend.py with the keys near_ema, far_ema, cfg and blend (and no 'ema'
key, so a loader that does not know the format fails instead of running one half).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

from .mapper import GRID02, Mapper
from .temporal import TemporalMapper


@dataclass
class BlendConfig:
    w_near: float = 1.0          # weight of the recurrent map near the car
    w_far: float = 0.0           # and far ahead
    x_switch: float = 20.0       # metres: centre of the ramp
    width: float = 10.0          # metres: length of the ramp (0 = step)
    t_single: float = 1.0        # temperatures (logits are divided by them)
    t_recurrent: float = 1.0

    def weight(self, x: torch.Tensor) -> torch.Tensor:
        r = (((self.x_switch - x) / self.width + 0.5).clamp(0, 1) if self.width > 0
             else (x < self.x_switch).to(x.dtype))
        return self.w_far + (self.w_near - self.w_far) * r


def mix(logits_single: torch.Tensor, logits_recurrent: torch.Tensor, w: torch.Tensor, cfg: BlendConfig) -> torch.Tensor:
    """(B, C, H, W) raw logits of both models and the weight w (broadcastable) -> log of the mixed probabilities."""
    ps = torch.softmax(logits_single.float() / cfg.t_single, 1)
    pr = torch.softmax(logits_recurrent.float() / cfg.t_recurrent, 1)
    return torch.log((w * pr + (1 - w) * ps).clamp_min(1e-8))


class BlendMapper(nn.Module):
    def __init__(self, single: Mapper, recurrent: TemporalMapper, cfg: BlendConfig):
        super().__init__()
        self.single, self.recurrent, self.blend = single, recurrent, cfg
        x = GRID02.x_min + (torch.arange(GRID02.H, dtype=torch.float32) + 0.5) * GRID02.res
        self.register_buffer("w", cfg.weight(x).view(1, 1, -1, 1), persistent=False)

    @property
    def m1(self) -> Mapper:
        """Rig geometry and data preparation (the two models share one configuration)."""
        return self.recurrent.m1

    def init_state(self, *a, **k):
        return self.recurrent.init_state(*a, **k)

    def step(self, images, rig, state, T_prior, dt, pix_valid=None, geo=None, correct: bool = True):
        if geo is None:
            geo = self.m1.geometry(rig, tuple(images.shape[-2:]))
        out, new = self.recurrent.step(images, rig, state, T_prior, dt, pix_valid, geo, correct)
        one = self.single(images, rig, pix_valid, geo)
        out = dict(out, logits_recurrent=out["logits"], logits_single=one["logits"])
        out["logits"] = mix(one["logits"], out["logits"], self.w, self.blend)
        return out, new


def same_inputs(cfg_a: dict, cfg_b: dict) -> bool:
    """Two checkpoints can be blended when they share the architecture and the data preparation (temperatures and
    other post-hoc entries of `extra` may differ)."""
    def key(c):
        c = {k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()}
        prep = {k: v for k, v in ((c.pop("extra", None) or {}).get("prep") or {}).items()}
        c.pop("pretrained", None)
        return c, prep
    return key(cfg_a) == key(cfg_b)


def save_blend(path, sd_single: dict, sd_recurrent: dict, cfg: BlendConfig, sources: dict):
    if not same_inputs(sd_single["cfg"], sd_recurrent["cfg"]):
        raise ValueError("the two checkpoints differ in architecture or data preparation")
    for sd in (sd_single, sd_recurrent):
        if (sd["cfg"].get("extra") or {}).get("logit_bias") is not None:
            raise ValueError("class biases are not supported in a blend")
    c = dict(sd_recurrent["cfg"])           # no temperature here: BlendConfig holds one per model
    c["extra"] = {k: v for k, v in (c.get("extra") or {}).items() if k != "temperature"}
    torch.save({"far_ema": sd_single["ema"], "near_ema": sd_recurrent["ema"], "cfg": c, "blend": asdict(cfg),
                "sources": sources}, path)
