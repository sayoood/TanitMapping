"""Classify media files (paths relative to the media root) for the Media page.  Pure functions, name based only.

Descriptions are qualitative on purpose: this module is public, the media themselves are not.
"""
from __future__ import annotations

import re

CATEGORIES = [
    {"id": "evidence", "title": "Evidence videos",
     "desc": "Long videos of complete evaluation clips, taken at even steps through a score ranking from the best to the "
             "worst: the camera with our map painted on the road, the labels and our map seen from above, and the scores."},
    {"id": "colour_zoom", "title": "Colour maps: zoom videos",
     "desc": "Close-up bird's-eye view of the road ahead (0.05 m per pixel, 48 m ahead by 20 m wide). Each video shows the "
             "camera, a per-frame error chart and three panels: the real map (the current frame projected on the ground), "
             "the colour model's prediction, and the target (the road colour of the whole clip)."},
    {"id": "colour_full", "title": "Colour maps: overview videos",
     "desc": "Wide bird's-eye view (100 m by 60 m at 0.2 m per pixel) with five panels: real map, colour model, target, "
             "error map and trust map. One video per clip and model run."},
    {"id": "semantic", "title": "Semantic maps: overlay videos",
     "desc": "The camera with the predicted road classes painted into the image, plus bird's-eye maps of Mode 1, 2 and 3 "
             "next to the labels, a real map, and a per-frame score chart over time."},
    {"id": "explainer", "title": "Explainer",
     "desc": "Motion-graphics explanation of the architecture on synthetic data only: any camera rig, set lifting, "
             "elevation hypotheses, footprint encoding, the three modes and deployment."},
    {"id": "colour_panels", "title": "Colour maps: evaluation panels",
     "desc": "Still panels from the colour evaluation: the front camera above the real map, the model, the target and the "
             "trust map. Variants: nominal (recorded front camera), cams3_split (three virtual cameras), real_3 (three "
             "recorded cameras)."},
    {"id": "checks", "title": "Diagnostics and checks",
     "desc": "Stills made while building and debugging targets and geometry: target rebuilds, road connectivity, night "
             "glare handling, projection and virtual-camera checks."},
    {"id": "other", "title": "Other", "desc": "Files that match no known naming pattern."},
]

CLIPS = {
    "00213e99adca": "night motorway, lane markings",
    "77d93cd24266": "city street at night, tram tracks",
    "ff9d2a66d2a2": "narrow forest road at night",
    "fcc9209b8e83": "day motorway, wall and tree shadows",
    "37616735658b": "night motorway in traffic (glare test)",
    "2ccc9a947611": "night road in traffic, tail-light glare (target test)",
}

RUNS = {
    "blend_v2": "combined map with a wide and a tele front camera: memory model close to the car, single-frame model "
                "farther ahead",
    "m2_v5": "memory model with a wide and a tele front camera",
    "blend_v1": "combined map: memory model close to the car, single-frame model farther ahead",
    "m1_v3_tele": "single-frame model with a wide and a tele front camera",
    "color_v1": "first colour model (implausible results)",
    "color_v2": "road only, blurred markings",
    "color_v2_re": "color_v2 re-scored on the ego-road targets",
    "color_v3": "sharper near markings",
    "color_v4": "night-glare-free targets, asphalt-lit relight, marking copy, trained with synthetic occluders",
    "color_v5": "colour v4 trained on with the obstacle-track boxes masked out of what it observes (coming)",
}

EVIDENCE = {
    "blend_v2": "Wide + tele combined map next to the earlier wide-only combined map, with the road behind the car and "
                "our road colour. The same clips as the blend_v1 video.",
    "m2_v5": "Wide + tele memory model, next to the same model without its tele camera. The same clips as the blend_v1 "
             "video.",
    "blend_v1": "Combined map from the wide camera, with the road behind the car and our road colour.",
    "m1_v3_tele": "Wide + tele: our map painted into both cameras, next to the map of the same model without its tele "
                  "camera. The same clips as the blend_v1 video.",
}

RULES = {
    "pg0.05_0.25": "lane-marking copy",
    "sr15np_pg": "marking copy with lighting correction of the surrounding asphalt (latest)",
    "objmask": "vehicles and people masked out of the observation with the obstacle-track boxes",
    "sharp": "same as sr15np_pg plus an occluder guard",
}

VARIANTS = {
    "nominal": "recorded front camera",
    "cams3_split": "three virtual cameras",
    "real_3": "three recorded cameras",
}

CHECK_DIRS = {
    "diag_color/cm3e": ("Road-only target rebuild", "Targets before and after the road-only rebuild (target and zoom views)."),
    "diag_color/egoroad": ("Ego-road connection", "Road region connected to the ego road."),
    "diag_color/cm4": ("Night glare fix", "Rows: old target above new target. Files ending in _conf show the target weight."),
    "diag_color/occl": ("Vehicle smear diagnosis", "One frame of colour v3, left to right: camera on the ground, target, "
                        "occluded cells, copy gate, generated colour, output, paint copy, output with the marking rule, "
                        "output with the occluder guard."),
    "diag_color/occl/aug": ("Synthetic occluders", "Camera images of one training batch with the boxes pasted in for "
                            "colour v4 (the target stays the clean road)."),
    "objmask": ("Object masks", "Front camera (top) and the obstacle-track boxes projected into it (bottom, red): the "
                "pixels kept out of the colour observation."),
    "lidar": ("LiDAR label check", "Labels (forward up) with the LiDAR's solid structure whitened and the occupied cells "
              "of moving vehicles (magenta) and other boxes (cyan) outlined; darkened cells are not checked."),
}

_CLIP = re.compile(r"^[0-9a-f]{12}$")


def _clip_in(name: str) -> str:
    m = re.match(r"([0-9a-f]{12})(?![0-9a-f])", name)
    return m.group(1) if m else ""


def describe(path: str) -> dict:
    p = path.replace("\\", "/").lstrip("/")
    parts = p.split("/")
    base = parts[-1]
    stem = base.rsplit(".", 1)[0]
    d = {"category": "other", "title": base, "desc": "", "clip": "", "run": "", "rule": "", "layout": "", "tags": []}

    if parts[0] == "videos" and len(parts) == 2:
        f = stem.split("__")
        clip = f[0] if _CLIP.match(f[0]) else ""
        d["clip"] = clip
        if f[0] == "evidence":
            run = f[1] if len(f) > 1 else ""
            d.update(category="evidence", run=run, layout="evidence", title=f"Evidence video ({run})",
                     desc=EVIDENCE.get(run, "Complete evaluation clips, from the best-scored to the worst."),
                     tags=[t for t in (run, "evidence") if t])
            return d
        if len(f) >= 3 and f[1] == "color":
            rest = f[2:]
            zoom = rest[-1] == "zoom"
            if zoom:
                rest = rest[:-1]
            d["run"] = rest[0] if rest else ""
            d["rule"] = rest[1] if len(rest) > 1 else ""
            d["layout"] = "zoom" if zoom else "overview"
            d["category"] = "colour_zoom" if zoom else "colour_full"
            d["title"] = " + ".join(x for x in (d["run"], d["rule"]) if x) + (", zoom" if zoom else ", overview")
            bits = [RUNS.get(d["run"], ""), RULES.get(d["rule"], "")]
            d["desc"] = "; ".join(b for b in bits if b)
        elif len(f) >= 2 and f[1] == "core":
            d.update(category="semantic", layout="overlay", title="Semantic overlay" + (f" ({'__'.join(f[2:])})" if len(f) > 2 else ""),
                     desc="Camera with predicted classes, Mode 1/2/3 maps against the labels.")
        if d["category"] != "other":
            d["tags"] = [t for t in (d["run"], d["rule"], d["layout"]) if t]
        return d

    if parts[0] == "explainer":
        d.update(category="explainer", layout="explainer", title=stem.replace("_", " "),
                 desc="Architecture explainer on synthetic data.", tags=["explainer"])
        return d

    if parts[0] == "color" and len(parts) == 4:
        run, variant = parts[1], parts[2]
        m = re.match(r"panel_(\d+)", stem)
        n = m.group(1) if m else stem
        d.update(category="colour_panels", run=run, layout=variant, title=f"{run} / {variant}, panel {n}",
                 desc=f"Evaluation panel; variant {variant}: {VARIANTS.get(variant, 'other camera set')}.",
                 tags=[run, variant])
        return d

    if parts[0] == "checks":
        sub = "/".join(parts[1:-1])
        d["category"] = "checks"
        d["clip"] = _clip_in(stem)
        d["layout"] = sub or "checks"
        info = CHECK_DIRS.get(sub)
        if info:
            d["title"] = f"{info[0]}: {stem}"
            d["desc"] = info[1]
        else:
            what = (sub.split("/")[-1] if sub else "checks").replace("_", " ")
            d["title"] = f"{what}: {stem}"
            d["desc"] = f"Check image from {sub or 'checks'}."
        d["tags"] = [t for t in ((sub.split("/")[-1] if sub else "checks"), "confidence" if stem.endswith("_conf") else "") if t]
        return d

    d["tags"] = []
    return d
