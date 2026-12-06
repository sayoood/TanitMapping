"""GPU batch preparation: rig tensors, geometric ground-ROI crop, rig randomisation, photometric augmentation,
BEV targets.  Everything the network sees is produced here, so train/eval/deploy share one code path."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..geometry.bev import codes_to_targets
from ..geometry.project import scale_rig
from ..geometry.virtual import crop_rows, mirror, render_virtual, roi_top, sample_virtual_rig, warp_grid

CROP_RATIO_REAL = 1 / 3        # rows / width fed to the network for real cameras (ground band)
CROP_RATIO_VIRT = 0.375


@dataclass
class AugConfig:
    p_virtual: float = 0.7
    nv_probs: tuple = (0.5, 0.3, 0.2)
    widths: tuple = (640, 768, 896)
    p_mirror: float = 0.2
    scale_range: tuple = (0.6, 1.0)
    photometric: bool = True


def r32(x: float) -> int:
    return max(32, int(round(x / 32)) * 32)


def src_rig(batch: dict, device, prefix: str = "cam_") -> dict:
    """Rig tensor (B, 1) of the recorded camera from the collated numpy params."""
    r = {k[len(prefix):]: v.to(device) for k, v in batch.items() if k.startswith(prefix)}
    out = {k: (v.long() if k == "kind" else v.float()) for k, v in r.items()}
    return {k: v[:, None] for k, v in out.items()}


def crop_real(img: torch.Tensor, rig: dict, width: int | None = None):
    """img (B, 3, H, W) float -> ground-band crop (B, 1, 3, Hc, W) and the matching rig."""
    B, _, H, W = img.shape
    Hc = min(H, r32(W * CROP_RATIO_REAL))
    top = roi_top(rig).clamp(max=float(H - Hc)).round()                    # (B, 1)
    rows = []
    for b in range(B):
        t = int(top[b, 0])
        rows.append(img[b, :, t:t + Hc])
    return torch.stack(rows)[:, None], crop_rows(rig, top, Hc)


def photometric(x: torch.Tensor, gen=None) -> torch.Tensor:
    """x (B, N, 3, H, W) in [0, 1]; independent jitter per camera (different ISPs)."""
    B, N = x.shape[:2]
    dev = x.device

    def U(lo, hi):
        return (torch.rand(B, N, 1, 1, 1, generator=gen) * (hi - lo) + lo).to(dev)

    x = x * U(0.7, 1.3)                                                    # gain
    m = x.mean(dim=(2, 3, 4), keepdim=True)
    x = (x - m) * U(0.75, 1.25) + m                                        # contrast
    g = x.mean(2, keepdim=True)
    x = (x - g) * U(0.6, 1.3) + g                                          # saturation
    x = x * (1 + U(-0.06, 0.06) * torch.tensor([1.0, 0.0, -1.0], device=dev).view(1, 1, 3, 1, 1))  # white balance
    x = x.clamp(0, 1) ** U(0.8, 1.25)                                      # gamma
    noise = (torch.rand(B, N, 1, 1, 1, generator=gen).to(dev) < 0.25).float() * U(0, 0.03)
    x = x + torch.randn_like(x) * noise
    blur = torch.rand(B * N, generator=gen) < 0.15
    if blur.any():
        xf = x.flatten(0, 1)
        k = torch.tensor([1.0, 2.0, 1.0], device=dev)
        k = (k[:, None] * k[None]) / 16
        xb = F.conv2d(F.pad(xf, (1, 1, 1, 1), mode="replicate"), k.expand(3, 1, 3, 3), groups=3)
        xf = torch.where(blur.to(dev).view(-1, 1, 1, 1), xb, xf)
        x = xf.view_as(x)
    return x.clamp(0, 1)


def prepare(batch: dict, device, train: bool, aug: AugConfig = AugConfig(), gen: torch.Generator | None = None,
            force_real: bool = False) -> dict:
    img = batch["img"].to(device, non_blocking=True).float() / 255.0      # (B, 3, 540, 960)
    codes = batch["codes"].to(device, non_blocking=True)
    rig = src_rig(batch, device)
    B = img.shape[0]
    m = torch.zeros(B, dtype=torch.bool, device=device)
    if train and aug.p_mirror > 0:
        m = (torch.rand(B, generator=gen) < aug.p_mirror).to(device)
        if m.any():
            img_m, rig_m = mirror(img, rig)
            img = torch.where(m.view(B, 1, 1, 1), img_m, img)
            rig = {k: torch.where(m.view(B, *([1] * (v.ndim - 1))), rig_m[k], v) for k, v in rig.items()}
            codes = torch.where(m.view(B, 1, 1), codes.flip(-1), codes)
    pix_valid = None
    use_virtual = train and not force_real and float(torch.rand(1, generator=gen)) < aug.p_virtual
    if use_virtual:
        nv = int(torch.multinomial(torch.tensor(aug.nv_probs, dtype=torch.float), 1, generator=gen)) + 1
        W = aug.widths[int(torch.randint(len(aug.widths), (1,), generator=gen))]
        Hc = r32(W * CROP_RATIO_VIRT)
        virt = sample_virtual_rig(rig, nv, W, Hc, gen)
        grid, valid = warp_grid(virt, rig, tuple(img.shape[-2:]))
        images = render_virtual(img, grid, valid)
        pix_valid = valid[:, :, None].float()
        rig = virt
    else:
        if train:
            s = float(torch.empty(1).uniform_(*aug.scale_range, generator=gen))
            if s < 0.999:
                H, W = img.shape[-2:]
                # width on the 32-px grid of the backbone (feature maps then tile the image exactly) and the same
                # scale on both axes (960 x 540 * k/30 is integral for widths on the 32 grid)
                Ws = r32(W * s)
                Hs = int(round(H * Ws / W))
                img = F.interpolate(img, size=(Hs, Ws), mode="bilinear", antialias=True, align_corners=False)
                rig = scale_rig(rig, Ws / W)
        images, rig = crop_real(img, rig)
    if train and aug.photometric:
        images = photometric(images, gen)
    frac, seen = codes_to_targets(codes, 2)
    return {"images": images, "rig": rig, "pix_valid": pix_valid, "frac": frac, "seen": seen, "codes": codes,
            "virtual": use_virtual, "mirrored": m}


def prepare_multicam(batch: dict, device) -> dict:
    """Real multi-camera batch (MultiCamFrameDataset): img (B, N, 3, H, W) uint8 -> per-camera ground-band crops."""
    img = batch["img"].to(device, non_blocking=True).float() / 255.0
    codes = batch["codes"].to(device, non_blocking=True)
    B, N, _, H, W = img.shape
    r = {k[4:]: v.to(device) for k, v in batch.items() if k.startswith("cam_")}
    rig = {k: (v.long() if k == "kind" else v.float()) for k, v in r.items()}           # (B, N, ...)
    Hc = min(H, r32(W * CROP_RATIO_REAL))
    top = roi_top(rig).clamp(max=float(H - Hc)).round()                                 # (B, N)
    crops = torch.stack([torch.stack([img[b, n, :, int(top[b, n]):int(top[b, n]) + Hc] for n in range(N)])
                         for b in range(B)])
    frac, seen = codes_to_targets(codes, 2)
    return {"images": crops, "rig": crop_rows(rig, top, Hc), "pix_valid": None, "frac": frac, "seen": seen,
            "codes": codes, "virtual": False, "mirrored": torch.zeros(B, dtype=torch.bool, device=device)}


def prepare_eval_rig(batch: dict, device, spec: dict | None) -> dict:
    """Deterministic evaluation input: the recorded camera (spec None) or a fixed virtual rig built from it
    (agnosticism suites: other camera models, FOVs, resolutions, orientations, positions, camera splits)."""
    from ..geometry.virtual import fixed_virtual_rig

    if not spec:
        return prepare(batch, device, train=False)
    if spec.get("real_cams"):
        return prepare_multicam(batch, device)
    img = batch["img"].to(device, non_blocking=True).float() / 255.0
    codes = batch["codes"].to(device, non_blocking=True)
    rig = src_rig(batch, device)
    scale = spec.get("res_scale")
    if scale and spec.get("model") is None:          # resolution-only perturbation of the real camera
        H, W = img.shape[-2:]
        Hs, Ws = int(round(H * scale)), int(round(W * scale))
        img2 = F.interpolate(img, size=(Hs, Ws), mode="bilinear", antialias=scale < 1, align_corners=False)
        images, rig2 = crop_real(img2, scale_rig(rig, Ws / W))
        frac, seen = codes_to_targets(codes, 2)
        return {"images": images, "rig": rig2, "pix_valid": None, "frac": frac, "seen": seen, "codes": codes,
                "virtual": False, "mirrored": torch.zeros(img.shape[0], dtype=torch.bool, device=device)}
    virt = fixed_virtual_rig(rig, spec)
    grid, valid = warp_grid(virt, rig, tuple(img.shape[-2:]))
    images = render_virtual(img, grid, valid)
    frac, seen = codes_to_targets(codes, 2)
    return {"images": images, "rig": virt, "pix_valid": valid[:, :, None].float(), "frac": frac, "seen": seen,
            "codes": codes, "virtual": True, "mirrored": torch.zeros(img.shape[0], dtype=torch.bool, device=device)}
