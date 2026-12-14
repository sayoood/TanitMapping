"""Mode 1 model (TanitMap-M1): any camera set -> BEV semantic map of the current frame.

images (B, N, 3, H, W) + rig tensor (B, N) -> logits (B, 8, 512, 320) on the 0.2 m model grid.

  shared image encoder (DINOv3 ConvNeXt-T + FPN)     strides 4 and 8, camera-blind
  geometry-grounded set lifting                      stride 8 -> 0.8 m grid, stride 4 -> 0.4 m grid
                                                     (+ stride 4 -> 0.2 m for x < near02, optional)
  BEV U-Net (0.4 / 0.8 / 1.6 / 3.2 m + transformer)  -> 0.4 m logits + 0.2 m refinement
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..geometry.bev import BevGrid
from .backbone import Backbone, FPNNeck
from .bevnet import BEVNet
from .color import ColorHead, ColorHead2, observe, ortho_geometry
from .lifter import GeoLifter

GRID08 = BevGrid(0.8, 0.0, 102.4, 32.0)    # 128 x 80
GRID04 = BevGrid(0.4, 0.0, 102.4, 32.0)    # 256 x 160
GRID02 = BevGrid(0.2, 0.0, 102.4, 32.0)    # 512 x 320 (output)


def near_grid(x_max: float) -> BevGrid:
    """Near part of the 0.2 m model grid (same origin and columns, rows for x < x_max)."""
    return BevGrid(0.2, 0.0, x_max, 32.0)


# GT window (x 0..100, y -30..30) inside the 0.2 m model grid
GT_ROWS02 = (0, 500)
GT_COLS02 = (10, 310)


@dataclass
class MapperConfig:
    backbone: str = "dinov3_convnext_tiny"
    pretrained: bool = True
    c8: int = 128
    c4: int = 32
    heads8: int = 4
    heads4: int = 2
    elev8: tuple = (-2.0, -1.0, 0.0, 1.0, 2.0)
    elev4: tuple = (-1.0, 0.0, 1.0)
    dims: tuple = (64, 160, 256, 384)
    depths: tuple = (1, 2, 2, 1)
    t_blocks: int = 4
    n_classes: int = 8
    freeze_stages: int = 2          # backbone stem + stages[0:2] (strides 4, 8) frozen: DINOv3 low-level features kept
    ckpt_lift: bool = False
    # ablation switches (defaults = the paper model)
    anchors: str = "elev"           # "elev": z_k = r tan(alpha_k) (Prop. 4); "metric": z_k = h_k
    height8: tuple = (-1.0, -0.5, 0.0, 0.5, 1.0)   # metric hypotheses (m), used only with anchors="metric";
    height4: tuple = (-0.5, 0.0, 0.5)              # they equal the angular ones at 28.6 m range
    jfe: bool = True                # Jacobian Footprint Encoding in the descriptor and the coverage descriptors
    color: bool = False             # road-surface colour head (tanitmap/models/color.py): rgb on a 0.1 m grid
    color_head: int = 1             # 1: ColorHead (color_v1), 2: ColorHead2 (relit copy, supervised gate, road mask),
                                    # 3: ColorHead2 with the asphalt-smoothed relight and the guarded paint copy
    near02: float = 0.0             # > 0: also lift stride-4 features to the 0.2 m grid for x < near02 m (lane
                                    # markings are ~0.15 m wide; near range is where cameras resolve them)
    extra: dict = field(default_factory=dict)


class Mapper(nn.Module):
    def __init__(self, cfg: MapperConfig = MapperConfig()):
        super().__init__()
        self.cfg = cfg
        self.backbone = Backbone(cfg.backbone, cfg.pretrained)
        self.neck = FPNNeck(self.backbone.channels, cfg.c8, cfg.c4)
        hyp8, hyp4 = (cfg.elev8, cfg.elev4) if cfg.anchors == "elev" else (cfg.height8, cfg.height4)
        self.lift8 = GeoLifter(cfg.c8, GRID08, hyp8, cfg.heads8, stride=8, anchors=cfg.anchors, jfe=cfg.jfe)
        self.lift4 = GeoLifter(cfg.c4, GRID04, hyp4, cfg.heads4, stride=4, anchors=cfg.anchors, jfe=cfg.jfe)
        if cfg.near02 > 0:
            self.lift2 = GeoLifter(cfg.c4, near_grid(cfg.near02), hyp4, cfg.heads4, stride=4, anchors=cfg.anchors,
                                   jfe=cfg.jfe)
        if cfg.ckpt_lift:      # the backward pass recomputes the lifting in another thread, where torch.compile builds a
            for m in (self.lift8, self.lift4, getattr(self, "lift2", None)):        # different graph: checkpointing fails
                if m is not None:
                    m.compiled = False
        self.bev = BEVNet(cfg.c4, cfg.c8, cfg.dims, cfg.depths, cfg.t_blocks, (GRID04.H, GRID04.W), 32, cfg.n_classes,
                          c02=cfg.c4 if cfg.near02 > 0 else 0)
        if cfg.color:
            self.color = (ColorHead2(cfg.dims[0], smooth_k=15, copy_paint=True) if cfg.color_head == 3 else
                          ColorHead2(cfg.dims[0]) if cfg.color_head == 2 else ColorHead(cfg.dims[0]))
        if cfg.freeze_stages > 0 and not self.backbone.is_vit:
            frozen = ("embeddings",) + tuple(f"stages.{i}." for i in range(cfg.freeze_stages))
            for n, p in self.backbone.m.named_parameters():
                if n.startswith(frozen):
                    p.requires_grad_(False)

    # ------------------------------------------------------------------ pieces (reused by Mode 2 and deploy)
    def image_features(self, images: torch.Tensor):
        B, N = images.shape[:2]
        f = self.backbone(images.flatten(0, 1))
        p8, p4 = self.neck(f)
        return p8.view(B, N, *p8.shape[1:]), p4.view(B, N, *p4.shape[1:])

    def coords(self):
        """Context for arithmetic on coordinates.  Under bfloat16 autocast matrix products round to 8 bits: a point 100 m
        ahead moves by up to 0.25 m, so projected points land a few pixels off (most in a tele camera) and a memory
        moved with the car lands up to 0.45 m off, again on every frame.  cfg.extra["exact_geometry"] keeps such products
        in full precision.  Every training sets it; a checkpoint without it was trained with the rounding and is run as
        it was trained, under the precision of its caller."""
        exact = (self.cfg.extra or {}).get("exact_geometry")
        return torch.autocast("cuda", enabled=False) if exact else contextlib.nullcontext()

    @torch.no_grad()
    def geometry(self, rig: dict, img_hw: tuple[int, int]) -> dict:
        with self.coords():
            return self._geometry(rig, img_hw)

    def _geometry(self, rig: dict, img_hw: tuple[int, int]) -> dict:
        H, W = img_hw
        # the ConvNeXt stem (4x4, stride 4) and downsamplers (2x2, stride 2) have no padding: floor sizes
        h8, w8 = H // 4 // 2, W // 4 // 2
        h4, w4 = H // 4, W // 4
        geo = {"g8": self.lift8.geometry(rig, (h8, w8)), "g4": self.lift4.geometry(rig, (h4, w4))}
        if hasattr(self, "lift2"):
            geo["g2"] = self.lift2.geometry(rig, (h4, w4))
        if self.cfg.color:
            geo["g01"] = ortho_geometry(rig, (H, W))
        return geo

    def features(self, images, pix_valid=None):
        """-> (p8, p4) image features and (v8, v4) pixel validity at their strides (None without pix_valid)."""
        p8, p4 = self.image_features(images)
        v8 = v4 = None
        if pix_valid is not None:
            pv = pix_valid.flatten(0, 1).float()
            v8 = F.adaptive_avg_pool2d(pv, p8.shape[-2:]).view(*pix_valid.shape[:2], 1, *p8.shape[-2:])
            v4 = F.adaptive_avg_pool2d(pv, p4.shape[-2:]).view(*pix_valid.shape[:2], 1, *p4.shape[-2:])
        return p8, p4, v8, v4

    def lift(self, images, rig, pix_valid=None, geo=None):
        """-> (b04 (B, c4, 256, 160), b08 (B, c8, 128, 80), b02 (B, c4, near rows, 320) or None)."""
        if geo is None:
            geo = self.geometry(rig, tuple(images.shape[-2:]))
        return self.lift_features(*self.features(images, pix_valid), geo)

    def lift_features(self, p8, p4, v8, v4, geo):
        b02 = None
        if self.training and self.cfg.ckpt_lift:
            b08 = checkpoint(self.lift8, p8, geo["g8"], v8, use_reentrant=False)
            b04 = checkpoint(self.lift4, p4, geo["g4"], v4, use_reentrant=False)
            if hasattr(self, "lift2"):
                b02 = checkpoint(self.lift2, p4, geo["g2"], v4, use_reentrant=False)
        else:
            b08 = self.lift8(p8, geo["g8"], v8)
            b04 = self.lift4(p4, geo["g4"], v4)
            if hasattr(self, "lift2"):
                b02 = self.lift2(p4, geo["g2"], v4)
        return b04, b08, b02

    @torch.no_grad()
    def zero_footprint_inputs(self):
        """Start the Jacobian Footprint Encoding from a model trained without it: the weights of its inputs, which such
        a model never used, are set to zero, so the output is unchanged at first and the encoding is learned."""
        for lifter in [m for m in (self.lift8, self.lift4, getattr(self, "lift2", None)) if m is not None]:
            lifter.geo[0].weight[:, 3:5] = 0                       # px/m along x and y in the descriptor
            lifter.out.weight[:, lifter.c + 1] = 0                 # the densest view of the cell (coverage descriptor)

    def enable_compile(self):
        """torch.compile the fixed-shape BEV network (1.6x on Thor).  Stored outside the module tree so
        state_dict keys and EMA copies are unaffected."""
        object.__setattr__(self, "_bev_fn", torch.compile(self.bev))

    def run_bev(self, b04, b08, b02=None):
        fn = self.__dict__.get("_bev_fn")
        return fn(b04, b08, b02) if (fn is not None and self.training) else self.bev(b04, b08, b02)

    def forward(self, images: torch.Tensor, rig: dict, pix_valid: torch.Tensor | None = None, geo: dict | None = None,
                obs_valid: torch.Tensor | None = None, mask_objects: bool = True):
        """obs_valid (B, N, 1, H, W): pixels that may be copied into the colour map (not the ego body); it only
        affects the colour observation, never the semantic map."""
        if self.cfg.color and geo is None:
            geo = self.geometry(rig, tuple(images.shape[-2:]))
        b04, b08, b02 = self.lift(images, rig, pix_valid, geo)
        out = self.run_bev(b04, b08, b02)
        out["b04"], out["b08"] = b04, b08
        lb = (self.cfg.extra or {}).get("logit_bias")              # post-hoc per-class biases (fit_logit_bias.py)
        if lb is not None:
            out["logits"] = out["logits"] + torch.tensor(lb, device=out["logits"].device,
                                                         dtype=out["logits"].dtype).view(1, -1, 1, 1)
        if self.cfg.color:
            obj = None
            if obs_valid is not None and obs_valid.shape[2] > 1:     # channel 1: object mask (obstacle tracks)
                obj = (obs_valid[:, :, 1:2] > 0.5).to(images.dtype)
                obs_valid = obs_valid[:, :, :1]
            ov = pix_valid if obs_valid is None else (obs_valid if pix_valid is None else pix_valid * obs_valid)
            if obj is not None:
                # share of each ground cell's camera evidence that falls on an object (scoring; objects stay visible)
                out["obj01"] = observe(obj.expand(-1, -1, 3, -1, -1), geo["g01"], ov)[:, :1]
                if mask_objects:                                       # an object is not road: never copy it
                    out["obs_unmasked"] = observe(images, geo["g01"], ov)   # the plain camera projection (baselines)
                    ov = (1 - obj) if ov is None else ov * (1 - obj)
            out["obs"] = observe(images, geo["g01"], ov)
            if self.cfg.color_head >= 2:
                out.update(self.color(out["feat04"], out["obs"], out["logits"], out["cov_logit"]))
            else:
                out.update(self.color(out["feat04"], out["obs"]))
        temp = (self.cfg.extra or {}).get("temperature")             # post-hoc calibration (fit_temperature.py)
        if temp:                                                      # after the colour head: its inputs stay as trained
            out["logits"] = out["logits"] / float(temp)
        return out


def crop_gt(x: torch.Tensor) -> torch.Tensor:
    """Model 0.2 m grid (.., 512, 320) -> GT window (.., 500, 300)."""
    return x[..., GT_ROWS02[0]:GT_ROWS02[1], GT_COLS02[0]:GT_COLS02[1]]
