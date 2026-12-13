"""GPU batch preparation: rig tensors, geometric ground-ROI crop, rig randomisation, photometric augmentation,
BEV targets.  Everything the network sees is produced here, so train/eval/deploy share one code path."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..geometry.bev import codes_to_targets
from ..geometry.project import scale_rig, stretch_rig
from ..geometry.virtual import crop_rows, mirror, render_virtual, roi_top, sample_virtual_rig, warp_grid

# Data-preparation options of a model (MapperConfig.extra["prep"], stored in its checkpoint and used identically in
# training, evaluation and deployment):
#   band: "stretch"   feed only the ground band (from the top of the mapped volume to the image bottom), resampled
#                     to the usual number of rows: more vertical pixels for the far road at the same cost
#   in_scale: s       isotropic input scale for real cameras (and virtual widths in training), relative to REF_W
#   source: "b1080"   train and evaluate Mode 1 on the native-resolution ground band (datasets._Clip) instead of
#                     the 960x540 packs.  Read by the datasets only: prepare() recognises a native source by its
#                     width and resamples it, so every scale above keeps its meaning (paths that load the 960 packs,
#                     such as the multi-camera and Mode-2 data, need no change)
#   second: "<camera>.<pack>"   a second recorded camera in every sample (datasets._Clip), e.g. the front tele camera;
#                     read by the datasets, joined to the rig by prepare() when the batch carries it
PREP_DEFAULT: dict = {}
REF_W = 960                    # source width the input scales refer to (the 960x540 packs)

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
    p_second: float = 0.8           # share of the training batches that use the second camera, if the data has one
    nv_max_second: int = 2          # at most this many virtual cameras beside it (memory)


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


def stretch_band(img: torch.Tensor, rig: dict, rows: int):
    """Ground band of each image, resampled to `rows` rows.  img (B, 3, H, W) float, rig (B, 1) ->
    (B, 1, 3, rows, W) and the cropped, vertically stretched rig (sy = rows / band height)."""
    B, _, H, W = img.shape
    top = roi_top(rig).clamp(max=float(H - 32)).round()                    # (B, 1)
    outs = []
    for b in range(B):
        t = int(top[b, 0])
        outs.append(F.interpolate(img[b:b + 1, :, t:], size=(rows, W), mode="bilinear", antialias=(H - t) > rows,
                                  align_corners=False))
    band = crop_rows(rig, top, 1)
    hb = (H - top).to(rig["pp"].dtype)
    band["size"] = torch.stack([rig["size"][..., 0], hb], -1)
    return torch.cat(outs)[:, None], stretch_rig(band, rows / hb)


def native_to_ref(img: torch.Tensor, rig: dict, in_scale: float):
    """A native-resolution source (wider than REF_W) resampled, antialiased, to the pixel density REF_W * in_scale
    from which virtual cameras are rendered (bilinear sampling of a much finer image would alias)."""
    H, W = img.shape[-2:]
    Ws = r32(REF_W * in_scale)
    if Ws >= W:
        return img, rig
    Hs = int(round(H * Ws / W))
    return (F.interpolate(img, size=(Hs, Ws), mode="bilinear", antialias=True, align_corners=False),
            scale_rig(rig, Ws / W))


def second_view(batch: dict, device, mirrored: torch.Tensor, hw: tuple[int, int]):
    """The second recorded camera at the size of the other views: (images (B, 1, 3, h, w), rig (B, 1), valid (B, 1, 1, h, w)).
    Scaled to the width w, cut to h rows from the top of its ground band; missing rows and frames are invalid."""
    h, w = hw
    img = batch["img2"].to(device, non_blocking=True).float() / 255.0
    rig = src_rig(batch, device, "cam2_")
    if mirrored.any():
        img_m, rig_m = mirror(img, rig)
        img = torch.where(mirrored.view(-1, 1, 1, 1), img_m, img)
        rig = {k: torch.where(mirrored.view(-1, *([1] * (v.ndim - 1))), rig_m[k], v) for k, v in rig.items()}
    H, W = img.shape[-2:]
    Hs = int(round(H * w / W))
    img = F.interpolate(img, size=(Hs, w), mode="bilinear", antialias=w < W, align_corners=False)
    rig = scale_rig(rig, w / W)
    val = batch["has2"].to(device).float().view(-1, 1, 1, 1).expand(-1, 1, Hs, w)
    if Hs < h:
        img, val = F.pad(img, (0, 0, 0, h - Hs)), F.pad(val, (0, 0, 0, h - Hs))
    top = roi_top(rig).clamp(max=float(max(Hs, h) - h)).round()
    cut = [(img[b, :, int(top[b, 0]):int(top[b, 0]) + h], val[b, :, int(top[b, 0]):int(top[b, 0]) + h])
           for b in range(img.shape[0])]
    return torch.stack([a for a, _ in cut])[:, None], crop_rows(rig, top, h), torch.stack([v for _, v in cut])[:, None]


def attach_ego(batch: dict, img: torch.Tensor) -> torch.Tensor:
    """Append the not-ego-body indicator (batch["ego"], 1 = ego body) as a 4th image channel, so that every
    geometric step of the input preparation (mirror, virtual re-rendering, scaling, band, crop) applies to it
    exactly as to the image.  No-op without batch["ego"] (only the colour track loads it).  With batch["veh"] (object
    mask from the obstacle tracks, 1 = object) a 5th channel carries it the same way."""
    if "ego" not in batch:
        return img
    e = batch["ego"].to(img.device, non_blocking=True).float()
    img = torch.cat([img, 1 - e.unsqueeze(-3)], -3)
    if "veh" in batch:
        img = torch.cat([img, batch["veh"].to(img.device, non_blocking=True).float().unsqueeze(-3)], -3)
    return img


def split_ego(images: torch.Tensor):
    """(B, N, C, H, W) -> images (B, N, 3, H, W) and obs_valid (B, N, C - 3, H, W), or None when C == 3: channel 0 =
    not the ego body, channel 1 (if present) = object (Mapper.forward masks objects out of the colour observation)."""
    if images.shape[2] == 3:
        return images, None
    return images[:, :, :3].contiguous(), images[:, :, 3:].contiguous()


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
            force_real: bool = False, prep: dict | None = None) -> dict:
    prep = prep or PREP_DEFAULT
    band = prep.get("band") == "stretch"
    in_scale = float(prep.get("in_scale", 1.0))
    img = batch["img"].to(device, non_blocking=True).float() / 255.0      # (B, 3, 540, 960) or a native band
    img = attach_ego(batch, img)
    native = img.shape[-1] != REF_W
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
    use_second = "img2" in batch and not (train and float(torch.rand(1, generator=gen)) >= aug.p_second)
    use_virtual = train and not force_real and float(torch.rand(1, generator=gen)) < aug.p_virtual
    if use_virtual:
        if native:
            img, rig = native_to_ref(img, rig, in_scale)
        nv = int(torch.multinomial(torch.tensor(aug.nv_probs, dtype=torch.float), 1, generator=gen)) + 1
        nv = min(nv, aug.nv_max_second) if use_second else nv
        W = aug.widths[int(torch.randint(len(aug.widths), (1,), generator=gen))]
        if in_scale != 1.0:
            W = r32(W * in_scale)
        Hc = r32(W * CROP_RATIO_VIRT)
        if band:      # virtual band magnified like the real one: a lower band, stretched to Hc rows
            sy = float(torch.empty(1).uniform_(1.0, 1.8, generator=gen))
            Hv = max(32, int(round(Hc / sy)))
            virt = stretch_rig(sample_virtual_rig(rig, nv, W, Hv, gen),
                               torch.full(rig["T"].shape[:1] + (nv,), Hc / Hv, device=device))
        else:
            virt = sample_virtual_rig(rig, nv, W, Hc, gen)
        grid, valid = warp_grid(virt, rig, tuple(img.shape[-2:]))
        images = render_virtual(img, grid, valid)
        pix_valid = valid[:, :, None].float()
        rig = virt
    else:
        s = float(torch.empty(1).uniform_(*aug.scale_range, generator=gen)) if train else 1.0
        s *= in_scale
        if native:
            s *= REF_W / img.shape[-1]
        if s < 0.999 or s > 1.001:
            H, W = img.shape[-2:]
            # width on the 32-px grid of the backbone (feature maps then tile the image exactly) and the same
            # scale on both axes (960 x 540 * k/30 is integral for widths on the 32 grid)
            Ws = r32(W * s)
            Hs = int(round(H * Ws / W))
            img = F.interpolate(img, size=(Hs, Ws), mode="bilinear", antialias=s < 1, align_corners=False)
            rig = scale_rig(rig, Ws / W)
        if band:
            images, rig = stretch_band(img, rig, r32(img.shape[-1] * CROP_RATIO_REAL))
        else:
            images, rig = crop_real(img, rig)
    images, obs_valid = split_ego(images)
    if use_second:
        im2, rig2, val2 = second_view(batch, device, m, tuple(images.shape[-2:]))
        if pix_valid is not None or not bool((val2 > 0.5).all()):
            one = torch.ones_like(images[:, :, :1]) if pix_valid is None else pix_valid
            pix_valid = torch.cat([one, val2], 1)
        images = torch.cat([images, im2], 1)
        rig = {k: torch.cat([rig[k], rig2[k].to(rig[k].dtype)], 1) for k in rig}
    if train and aug.photometric:
        images = photometric(images, gen)
    frac, seen = codes_to_targets(codes, 2)
    return {"images": images, "rig": rig, "pix_valid": pix_valid, "frac": frac, "seen": seen, "codes": codes,
            "virtual": use_virtual, "mirrored": m, "obs_valid": obs_valid}


def prepare_multicam(batch: dict, device, prep: dict | None = None) -> dict:
    """Real multi-camera batch (MultiCamFrameDataset): img (B, N, 3, H, W) uint8 -> per-camera ground-band crops."""
    prep = prep or PREP_DEFAULT
    img = attach_ego(batch, batch["img"].to(device, non_blocking=True).float() / 255.0)
    codes = batch["codes"].to(device, non_blocking=True)
    B, N, C, H, W = img.shape
    r = {k[4:]: v.to(device) for k, v in batch.items() if k.startswith("cam_")}
    rig = {k: (v.long() if k == "kind" else v.float()) for k, v in r.items()}           # (B, N, ...)
    in_scale = float(prep.get("in_scale", 1.0))
    if in_scale != 1.0:
        Ws = r32(W * in_scale)
        Hs = int(round(H * Ws / W))
        img = F.interpolate(img.flatten(0, 1), size=(Hs, Ws), mode="bilinear", antialias=in_scale < 1,
                            align_corners=False).view(B, N, C, Hs, Ws)
        rig = scale_rig(rig, Ws / W)
        H, W = Hs, Ws
    if prep.get("band") == "stretch":
        rows = r32(W * CROP_RATIO_REAL)
        per_cam = [stretch_band(img[:, n], {k: v[:, n:n + 1] for k, v in rig.items()}, rows) for n in range(N)]
        crops, obs_valid = split_ego(torch.cat([c for c, _ in per_cam], 1))
        rig_s = {k: torch.cat([rr[k] for _, rr in per_cam], 1) for k in per_cam[0][1]}
        frac, seen = codes_to_targets(codes, 2)
        return {"images": crops, "rig": rig_s, "pix_valid": None, "frac": frac, "seen": seen,
                "codes": codes, "virtual": False, "mirrored": torch.zeros(B, dtype=torch.bool, device=device),
                "obs_valid": obs_valid}
    Hc = min(H, r32(W * CROP_RATIO_REAL))
    top = roi_top(rig).clamp(max=float(H - Hc)).round()                                 # (B, N)
    crops = torch.stack([torch.stack([img[b, n, :, int(top[b, n]):int(top[b, n]) + Hc] for n in range(N)])
                         for b in range(B)])
    crops, obs_valid = split_ego(crops)
    frac, seen = codes_to_targets(codes, 2)
    return {"images": crops, "rig": crop_rows(rig, top, Hc), "pix_valid": None, "frac": frac, "seen": seen,
            "codes": codes, "virtual": False, "mirrored": torch.zeros(B, dtype=torch.bool, device=device),
            "obs_valid": obs_valid}


def prepare_eval_rig(batch: dict, device, spec: dict | None, prep: dict | None = None) -> dict:
    """Deterministic evaluation input: the recorded camera (spec None) or a fixed virtual rig built from it
    (agnosticism suites: other camera models, FOVs, resolutions, orientations, positions, camera splits).
    prep: the model's data-preparation options (applied to real cameras)."""
    from ..geometry.virtual import fixed_virtual_rig

    if not spec:
        return prepare(batch, device, train=False, prep=prep)
    if spec.get("real_cams"):
        return prepare_multicam(batch, device, prep)
    img = attach_ego(batch, batch["img"].to(device, non_blocking=True).float() / 255.0)
    codes = batch["codes"].to(device, non_blocking=True)
    rig = src_rig(batch, device)
    prep = prep or PREP_DEFAULT
    native = img.shape[-1] != REF_W
    scale = spec.get("res_scale")
    if scale and spec.get("model") is None:          # resolution-only perturbation of the real camera
        scale = scale * float(prep.get("in_scale", 1.0))
        H, W = img.shape[-2:]
        if native:
            scale *= REF_W / W
        Hs, Ws = int(round(H * scale)), int(round(W * scale))
        img2 = F.interpolate(img, size=(Hs, Ws), mode="bilinear", antialias=scale < 1, align_corners=False)
        if prep.get("band") == "stretch":
            images, rig2 = stretch_band(img2, scale_rig(rig, Ws / W), r32(Ws * CROP_RATIO_REAL))
        else:
            images, rig2 = crop_real(img2, scale_rig(rig, Ws / W))
        images, obs_valid = split_ego(images)
        frac, seen = codes_to_targets(codes, 2)
        return {"images": images, "rig": rig2, "pix_valid": None, "frac": frac, "seen": seen, "codes": codes,
                "virtual": False, "mirrored": torch.zeros(img.shape[0], dtype=torch.bool, device=device),
                "obs_valid": obs_valid}
    if native:
        img, rig = native_to_ref(img, rig, float(prep.get("in_scale", 1.0)))
    virt = fixed_virtual_rig(rig, spec)
    grid, valid = warp_grid(virt, rig, tuple(img.shape[-2:]))
    images, obs_valid = split_ego(render_virtual(img, grid, valid))
    frac, seen = codes_to_targets(codes, 2)
    return {"images": images, "rig": virt, "pix_valid": valid[:, :, None].float(), "frac": frac, "seen": seen,
            "codes": codes, "virtual": True, "mirrored": torch.zeros(img.shape[0], dtype=torch.bool, device=device),
            "obs_valid": obs_valid}
