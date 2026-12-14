#!/usr/bin/env python
"""Structural agnosticism properties of Mode 1, checked numerically (paper Sec. 4, Prop. 1).

  python tests/test_agnostic_props.py [--ckpt runs/m1_v1/ckpt_best.pt]

  P1a  permutation invariance:  f({A, B, C}) == f({C, A, B})                      (all cells, logits)
  P1b  non-interference:        f({A}) == f({A, Z})  when camera Z sees none of the map grid
  P1c  locality:                adding camera B changes only cells inside B's footprint (+ BEV receptive field)
  P2   determinism of rig compilation: deploy graph (frozen geometry) == training graph
  P3   Mode 2: deploy step == TemporalMapper.step
  P4   Mode 2 with several cameras: the motion correction equals that of the main camera alone, in any camera order
  P5   precision: with cfg.extra["exact_geometry"], bfloat16 autocast changes neither the projected points nor the
       motion of the memory; without it (older checkpoints) both follow autocast, as these models were trained

Writes runs/eval/props/<name>.json.  Exits non-zero if a property fails.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tanitmap import paths  # noqa: E402
from tanitmap.data import calib, corpus  # noqa: E402
from tanitmap.deploy.runtime import DeployM1  # noqa: E402
from tanitmap.geometry.virtual import crop_rows, roi_top  # noqa: E402
from tanitmap.models.mapper import GRID04, Mapper, MapperConfig, crop_gt  # noqa: E402

H, W = 320, 960


def rig_for(clip_id: str, cams: list[str], dev="cuda") -> dict:
    arrs = [calib.cam_arrays(clip_id, c, 0.5) for c in cams]
    r = {k: torch.stack([torch.as_tensor(a[k]) for a in arrs])[None].to(dev) for k in arrs[0]}
    r = {k: (v.long() if k == "kind" else v.double()) for k, v in r.items()}
    top = roi_top(r).clamp(max=540 - H).round()
    return {k: (v.float() if v.dtype == torch.float64 else v) for k, v in crop_rows(r, top, H).items()}


def sub(rig: dict, idx: list[int]) -> dict:
    return {k: v[:, idx] for k, v in rig.items()}


@torch.no_grad()
def run(m, imgs, rig):
    out = m(imgs, rig)
    return out["logits"].float(), out["b04"].float(), out["b08"].float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg, m2_state = MapperConfig(), None
    if a.ckpt:                                              # the checkpoint's own architecture
        sd = torch.load(paths.ROOT / a.ckpt, map_location="cpu", weights_only=False)
        cfg = MapperConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in sd["cfg"].items()})
        cfg.pretrained = False
    m = Mapper(cfg)
    if a.ckpt:
        w = sd.get("ema", sd.get("model"))
        if any(k.startswith("m1.") for k in w):
            m2_state = w
            w = {k[3:]: v for k, v in w.items() if k.startswith("m1.")}
        m.load_state_dict(w)
    m = m.cuda().eval()
    clip = corpus.by_split("eval")[0].clip_id
    cams = [corpus.FRONT, "camera_cross_left_120fov", "camera_cross_right_120fov", "camera_rear_tele_30fov"]
    rig = rig_for(clip, cams)
    imgs = torch.rand(1, len(cams), 3, H, W, device="cuda")
    res = {"name": a.name or (Path(a.ckpt).parent.name if a.ckpt else "pretrained_init"), "ckpt": a.ckpt}
    ok = True

    # the rear tele camera must see none of the forward map grid
    g = m.geometry(sub(rig, [3]), (H, W))
    n_vis = int(g["g4"]["valid"].sum() + g["g8"]["valid"].sum())
    res["rear_tele_visible_samples"] = n_vis

    # P1a permutation invariance (3 cameras)
    L1, b4a, _ = run(m, imgs[:, [0, 1, 2]], sub(rig, [0, 1, 2]))
    L2, b4b, _ = run(m, imgs[:, [2, 0, 1]], sub(rig, [2, 0, 1]))
    d = float((L1 - L2).abs().max())
    res["P1a_permutation_max_abs_logit_diff"] = d
    res["P1a_permutation_lift_diff"] = float((b4a - b4b).abs().max())
    ok &= d < 1e-3

    # P1b non-interference (front vs front + camera that sees nothing)
    L1, b41, b81 = run(m, imgs[:, [0]], sub(rig, [0]))
    L2, b42, b82 = run(m, imgs[:, [0, 3]], sub(rig, [0, 3]))
    d = float((L1 - L2).abs().max())
    res["P1b_noninterference_max_abs_logit_diff"] = d
    res["P1b_noninterference_lift_diff"] = max(float((b41 - b42).abs().max()), float((b81 - b82).abs().max()))
    ok &= (d < 1e-3) and n_vis == 0

    # P1c locality: front vs front + cross-left; lifted features change only where cross-left has samples
    _, b4f, _ = run(m, imgs[:, [0]], sub(rig, [0]))
    _, b4fl, _ = run(m, imgs[:, [0, 1]], sub(rig, [0, 1]))
    gl = m.geometry(sub(rig, [1]), (H, W))["g4"]["valid"].any(2).view(-1)          # cells cross-left sees
    changed = ((b4f - b4fl).abs().amax(1).view(-1) > 1e-4)
    res["P1c_changed_cells"] = int(changed.sum())
    res["P1c_changed_outside_footprint"] = int((changed & ~gl.to(changed.device)).sum())
    ok &= res["P1c_changed_outside_footprint"] == 0

    # P2 rig compilation equivalence (deploy graph vs training graph), single front camera, fp32
    dm = DeployM1(m, sub(rig, [0]), (H, W)).cuda().eval()
    with torch.no_grad():
        Ld = dm(imgs[0, [0]]).float()
    d = float((crop_gt(L1) - Ld).abs().max())
    res["P2_deploy_vs_train_max_abs_logit_diff"] = d
    ok &= d < 1e-3

    # P3 Mode-2 deploy step == TemporalMapper.step (fp32, correction on, non-trivial state and weights)
    from tanitmap.deploy.runtime import DeployM2
    from tanitmap.models.temporal import TemporalMapper, se2

    tm = TemporalMapper(m).cuda().eval()
    if m2_state is not None:
        tm.load_state_dict(m2_state)
    else:                                                   # random but small: exercise every branch
        g = torch.Generator(device="cpu").manual_seed(1)
        with torch.no_grad():
            for mod in (tm.pose.fc, tm.gru04.h, tm.gru08.h, tm.gru04.zr, tm.gru08.zr):
                mod.weight.add_(torch.randn(mod.weight.shape, generator=g).cuda() * 0.01)
    r1 = sub(rig, [0])
    st = {"S04": torch.randn(1, tm.c4, 256, 160, device="cuda") * 0.5,
          "S08": torch.randn(1, tm.c8, 128, 80, device="cuda") * 0.5,
          "E04": torch.rand(1, 1, 256, 160, device="cuda") * 5, "E08": torch.rand(1, 1, 128, 80, device="cuda") * 5}
    Tp = se2(torch.tensor([1.1], device="cuda"), torch.tensor([0.05], device="cuda"), torch.tensor([0.01], device="cuda"))
    dtt = torch.tensor([0.1], device="cuda")
    with torch.no_grad():
        o_ref, s_ref = tm.step(imgs[:, [0]], r1, dict(st), Tp, dtt, None, correct=True)
        dm2 = DeployM2(tm, r1, (H, W)).cuda().eval()
        o_dep = dm2(imgs[0, [0]], st["S04"], st["S08"], st["E04"], st["E08"], Tp, dtt)
    d = float((crop_gt(o_ref["logits"]).float() - o_dep[0].float()).abs().max())
    res["P3_m2_deploy_vs_step_max_abs_logit_diff"] = d
    res["P3_m2_T_used_diff"] = float((s_ref["T_used"] - o_dep[5]).abs().max())
    ok &= d < 1e-3

    # P4 several cameras: the motion correction is that of the main camera alone, whatever the order of the cameras, and
    # the deploy step (with the main camera's memory as extra state) still equals TemporalMapper.step
    def drive(idx, n=4):
        s, Ts = None, []
        with torch.no_grad():
            for t in range(n):
                im = imgs[:, idx].roll(3 * t, -1)                                      # a view that changes
                o, s = tm.step(im, sub(rig, idx), s, None if s is None else Tp, dtt if t else dtt * 0, None)
                Ts.append(s["T_used"])
        return o, s, torch.stack(Ts)

    _, s1, Ta = drive([0])
    _, s3, Tb = drive([0, 1, 2])
    _, _, Tc = drive([2, 0, 1])
    res["P4_one_camera_keeps_one_memory"] = "P08" not in s1 and "P08" in s3
    res["P4_T_3cam_vs_main_alone"] = float((Ta - Tb).abs().max())
    res["P4_T_camera_order"] = float((Tb - Tc).abs().max())
    with torch.no_grad():
        idx = [2, 0, 1]
        st3 = {k: s3[k] for k in ("S04", "S08", "E04", "E08", "P08", "PE08")}
        o_ref, s_ref = tm.step(imgs[:, idx], sub(rig, idx), dict(st3), Tp, dtt, None)
        o_dep = DeployM2(tm, sub(rig, idx), (H, W)).cuda().eval()(
            imgs[0, idx], st3["S04"], st3["S08"], st3["E04"], st3["E08"], Tp, dtt, st3["P08"], st3["PE08"])
    d = float((crop_gt(o_ref["logits"]).float() - o_dep[0].float()).abs().max())
    res["P4_deploy_vs_step_max_abs_logit_diff"] = d
    res["P4_deploy_pose_memory_diff"] = float((s_ref["P08"] - o_dep[6]).abs().max())
    ok &= (res["P4_one_camera_keeps_one_memory"] and max(res["P4_T_3cam_vs_main_alone"], res["P4_T_camera_order"]) < 1e-3
           and d < 1e-3 and res["P4_deploy_pose_memory_diff"] < 1e-3)

    # P5 coordinates under autocast: projected points in pixels, the moved memory in metres (it holds its own coordinates)
    old, r5 = m.cfg.extra, sub(rig, [0, 1])
    here = GRID04.centers("cuda").permute(2, 0, 1)[None]
    inside = (here[0, 0] > 5) & (here[0, 0] < 95) & (here[0, 1].abs() < 25)             # cells that stay on the map
    with torch.no_grad():
        g0, w0 = m.geometry(r5, (H, W)), tm._warp(here, Tp, GRID04)
        for name, flag in (("exact", True), ("as_trained", False)):
            m.cfg.extra = {**(old or {}), "exact_geometry": flag}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                g1, w1 = m.geometry(r5, (H, W)), tm._warp(here, Tp, GRID04)
            both = g0["g4"]["valid"] & g1["g4"]["valid"]
            res[f"P5_{name}_max_pixel_diff"] = float(((g0["g4"]["grid"] - g1["g4"]["grid"]).abs().amax(-1) * both).max()) * W / 2
            res[f"P5_{name}_max_memory_diff_m"] = float((w0 - w1)[0, :, inside].abs().max())
    m.cfg.extra = old
    ok &= max(res["P5_exact_max_pixel_diff"], res["P5_exact_max_memory_diff_m"]) < 1e-6
    ok &= min(res["P5_as_trained_max_pixel_diff"], res["P5_as_trained_max_memory_diff_m"]) > 0.05

    # per-cell view counts (cameras seeing a 0.4 m cell at any anchor) for real 1/3/7-camera rigs (Corollary 1)
    sets = {1: [corpus.FRONT], 3: [corpus.FRONT, "camera_cross_left_120fov", "camera_cross_right_120fov"],
            7: corpus.CAMERAS_PAI}
    hist = {}
    for n, cs in sets.items():
        gg = m.geometry(rig_for(clip, cs), (H, W))["g4"]["valid"]                      # (1, N, K, P)
        cnt = gg.any(2).sum(1).view(-1)
        hist[str(n)] = {str(int(k)): int((cnt == k).sum()) for k in range(1, n + 1) if int((cnt == k).sum()) > 0}
    res["view_count_hist"] = hist

    res["pass"] = bool(ok)
    od = paths.RUNS / "eval" / "props"
    od.mkdir(parents=True, exist_ok=True)
    (od / f"{res['name']}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
