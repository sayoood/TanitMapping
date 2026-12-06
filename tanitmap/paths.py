"""Filesystem layout of a TanitMapping installation.

Everything lives under one root (default: /home/nvidia/sam3_map_gt on thor3), kept apart from any other
project on the machine.  Override with TANITMAP_ROOT.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("TANITMAP_ROOT", "/home/nvidia/sam3_map_gt"))
DATA = ROOT / "data"
GT_DIR = DATA / "sam3_gt_v3"                 # <sha12>.sam3mapgt.npz  (label-only, non-causal)
CORPUS = DATA / "corpus"                     # HF Sayood/tanitad-v7-training-corpus (partial snapshot)
FRAMES = DATA / "frames"                     # <cid>.<camera>.jpk  (JPEG packs on the 10 Hz GT grid)
UPSTREAM = DATA / "pai_av"                   # extra cameras range-read from nvidia/PhysicalAI-Autonomous-Vehicles
WORLDMAP = CORPUS / "semantic_maps" / "worldmap"
RUNS = ROOT / "runs"
CACHE = ROOT / "cache"
LOGS = ROOT / "logs"
MEDIA = ROOT / "media"                       # renders, videos (contain dataset imagery: private)
SECRETS = ROOT / ".secrets"


def hf_token() -> str | None:
    p = SECRETS / "hf_token"
    if p.exists():
        return p.read_text().strip()
    return os.environ.get("HF_TOKEN")


# model weights cache stays inside the project root (never the shared ~/.cache of other projects)
os.environ.setdefault("HF_HOME", str(CACHE / "hf"))
if "HF_TOKEN" not in os.environ and (SECRETS / "hf_token").exists():
    os.environ["HF_TOKEN"] = (SECRETS / "hf_token").read_text().strip()
