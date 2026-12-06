"""Pipeline jobs launched from the UI: a whitelist of commands with validated arguments (no free-form shell).

Each job runs detached (setsid) with its own log; progress comes from the run's progress.json (training/eval)
or from the log tail.  Job records live in runs/jobs.jsonl.  status() also lists project jobs the UI did not
start (pipeline scripts, shells), found by a process scan; those are marked external and cannot be stopped here.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from .. import paths

REPO = Path(__file__).resolve().parents[2]
PY = sys.executable
JOBS_FILE = paths.RUNS / "jobs.jsonl"
NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")
PATH_RE = re.compile(r"^[A-Za-z0-9_./\-]{1,200}$")


def _ckpt(p: str) -> str:
    if not PATH_RE.match(p) or ".." in p:
        raise ValueError("bad checkpoint path")
    full = (paths.ROOT / p) if not p.startswith("/") else Path(p)
    if not str(full.resolve()).startswith(str(paths.RUNS.resolve())) or not full.exists():
        raise ValueError(f"checkpoint not found under runs/: {p}")
    return str(full)


def _name(s: str) -> str:
    if not NAME_RE.match(s):
        raise ValueError("bad name")
    return s


def _int(v, lo, hi) -> str:
    v = int(v)
    if not lo <= v <= hi:
        raise ValueError("out of range")
    return str(v)


JOB_TYPES = {
    "fetch_frames": {"desc": "Download + pack front-camera frames for all GT clips",
                     "build": lambda a: [PY, "scripts/data/fetch_frames.py", "--workers", _int(a.get("workers", 6), 1, 12)]},
    "train_prior": {"desc": "Stage 0: road-structure prior (masked BEV autoencoder on GT maps)",
                    "build": lambda a: [PY, "scripts/train/train_prior.py", "--run", _name(a["run"]),
                                        "--steps", _int(a.get("steps", 12000), 100, 200000)],
                    "run_dir": lambda a: a["run"]},
    "train_m1": {"desc": "Stage 1/2: Mode-1 mapper with rig randomisation",
                 "build": lambda a: [PY, "scripts/train/train_m1.py", "--run", _name(a["run"]),
                                     "--steps", _int(a.get("steps", 20000), 100, 400000),
                                     "--bs", _int(a.get("bs", 8), 1, 32)]
                 + (["--init-bev", _ckpt(a["init_bev"])] if a.get("init_bev") else [])
                 + (["--init", _ckpt(a["init"])] if a.get("init") else [])
                 + (["--rig-filter", a["rig_filter"]] if a.get("rig_filter") in ("A", "B") else [])
                 + (["--resume"] if a.get("resume") else []),
                 "run_dir": lambda a: a["run"]},
    "train_m2": {"desc": "Stage 3: Mode-2 temporal mapper (memory + ego-motion correction)",
                 "build": lambda a: [PY, "scripts/train/train_m2.py", "--run", _name(a["run"]),
                                     "--init", _ckpt(a["init"]), "--steps", _int(a.get("steps", 8000), 100, 200000)]
                 + (["--resume"] if a.get("resume") else []),
                 "run_dir": lambda a: a["run"]},
    "eval": {"desc": "Run an evaluation suite on a checkpoint",
             "build": lambda a: [PY, "scripts/eval/run_eval.py", "--suite", _name(a["suite"]), "--ckpt", _ckpt(a["ckpt"])]
             + (["--name", _name(a["name"])] if a.get("name") else [])
             + (["--max-clips", _int(a["max_clips"], 1, 1000)] if a.get("max_clips") else [])},
    "bench_latency": {"desc": "Deploy latency/memory benchmark (eager, compiled, TensorRT) for 1/3/7 cameras",
                      "build": lambda a: [PY, "scripts/eval/bench_latency.py", "--ckpt", _ckpt(a["ckpt"])]},
    "render_video": {"desc": "Render an overlay video for a clip",
                     "build": lambda a: [PY, "scripts/viz/render_video.py", "--clip", _name(a["clip"]),
                                         "--src", a["src"] if PATH_RE.match(a.get("src", "")) else "core"]},
}


def _records() -> list[dict]:
    if not JOBS_FILE.exists():
        return []
    out = {}
    for line in JOBS_FILE.read_text().splitlines():
        try:
            r = json.loads(line)
            out[r["id"]] = {**out.get(r["id"], {}), **r}
        except Exception:
            pass
    return list(out.values())


def _append(rec: dict):
    JOBS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(JOBS_FILE, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        st = Path(f"/proc/{pid}/stat").read_text().split()[2]
        return st != "Z"
    except Exception:
        return True


def start(job_type: str, args: dict) -> dict:
    spec = JOB_TYPES[job_type]
    cmd = spec["build"](args)
    jid = f"{job_type}-{int(time.time())}"
    log = paths.LOGS / f"job_{jid}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as lf:
        p = subprocess.Popen(cmd, cwd=str(REPO), stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True)
    rec = {"id": jid, "type": job_type, "args": args, "cmd": cmd, "pid": p.pid, "log": str(log),
           "started": time.time(), "run_dir": spec.get("run_dir", lambda a: None)(args)}
    _append(rec)
    return rec


def stop(jid: str) -> dict:
    if jid.startswith("ext-"):          # a pipeline step: stopping it here would silently break its chain
        return {"ok": False, "reason": "started outside the UI (pipeline or shell); stop it there"}
    for r in _records():
        if r["id"] == jid and _alive(r["pid"]):
            os.killpg(os.getpgid(r["pid"]), signal.SIGTERM)
            _append({"id": jid, "stopped": time.time()})
            return {"ok": True}
    return {"ok": False}


SCRIPT_RE = re.compile(r"(?:^|/)scripts/(?:train|eval|data|viz)/(\w+)\.py$")


def _proc_stat(pid: int) -> list[str]:
    """Fields of /proc/<pid>/stat after the command name (field 3 = state is index 0)."""
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()


def _started(pid: int) -> float:
    btime = next(int(line.split()[1]) for line in open("/proc/stat") if line.startswith("btime"))
    return btime + int(_proc_stat(pid)[19]) / os.sysconf("SC_CLK_TCK")


def _flag(args: list[str], flag: str) -> str | None:
    return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None


def _external(known: set[int]) -> list[dict]:
    """Project jobs running on the host that the UI did not start (pipeline scripts, shells), found by a process
    scan.  Data-loader workers (children with the same command line) are folded into their parent."""
    procs: dict[int, tuple[list[str], str]] = {}
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            args = [a.decode(errors="replace") for a in (p / "cmdline").read_bytes().split(b"\0") if a]
        except OSError:
            continue
        for a in args[:3]:
            m = SCRIPT_RE.search(a)
            if m:
                procs[int(p.name)] = (args, m.group(1))
                break
    out = []
    for pid, (args, script) in procs.items():
        try:
            st = _proc_stat(pid)
            if st[0] == "Z":
                continue
            ppid = int(st[1])
            started = _started(pid)
        except (OSError, ValueError, IndexError, StopIteration):
            continue
        if pid in known or ppid in known or (ppid in procs and procs[ppid][0] == args):
            continue
        run_dir = None
        if script.startswith("train_"):
            run_dir = _flag(args, "--run")
        elif script == "run_eval":
            suite, ck = _flag(args, "--suite"), _flag(args, "--ckpt")
            name = _flag(args, "--name") or (Path(ck).parent.name if ck else None)
            run_dir = f"eval/{suite}/{name}" if suite and name else None
        try:
            log = os.readlink(f"/proc/{pid}/fd/1")
        except OSError:
            log = ""
        flags = {a[2:]: _flag(args, a) for a in args if a.startswith("--")}
        out.append({"id": f"ext-{pid}", "type": "eval" if script == "run_eval" else script, "args": flags,
                    "cmd": args, "pid": pid, "log": log if log.startswith("/") else "", "started": started,
                    "run_dir": run_dir, "external": True})
    return out


def _log_progress(lines: list[str]) -> dict | None:
    """Progress of a data job that logs JSON lines with "i" and "n" (scripts/data/build_colormap.py)."""
    recs = []
    for line in lines:
        try:
            d = json.loads(line)
        except Exception:
            continue
        if isinstance(d, dict) and "i" in d and "n" in d:
            recs.append(d)
    if not recs:
        return None
    last = recs[-1]
    secs = [d["s"] for d in recs[-20:] if isinstance(d.get("s"), (int, float))]
    eta = (last["n"] - last["i"] - 1) * sum(secs) / len(secs) if secs else None
    return {"step": last["i"] + 1, "total": last["n"], "eta_s": eta, "status": "running"}


def status() -> list[dict]:
    recs = _records()
    known = {r["pid"] for r in recs if _alive(r["pid"])}
    out = []
    for r in sorted(recs + _external(known), key=lambda r: -r["started"]):
        r = dict(r)
        r["alive"] = True if r.get("external") else _alive(r["pid"])
        if r.get("run_dir"):
            pj = paths.RUNS / r["run_dir"] / "progress.json"
            if pj.exists():
                try:
                    r["progress"] = json.loads(pj.read_text())
                except Exception:
                    pass
        try:
            with open(r["log"], "rb") as f:
                f.seek(0, 2)
                n = f.tell()
                f.seek(max(0, n - 6000))
                lines = f.read().decode(errors="replace").splitlines()
            r["log_tail"] = lines[-12:]
            if "progress" not in r:
                lp = _log_progress(lines)
                if lp:
                    r["progress"] = lp
        except Exception:
            r["log_tail"] = []
        pr = r.get("progress")
        if pr and pr.get("eta_s") is None and pr.get("elapsed_s") and pr.get("step") and pr.get("total"):
            pr["eta_s"] = pr["elapsed_s"] / pr["step"] * max(0, pr["total"] - pr["step"])
        out.append(r)
    return out


def runs() -> list[dict]:
    """All training runs with their progress and config (also those not started from the UI)."""
    out = []
    for d in sorted(paths.RUNS.glob("*/progress.json")):
        try:
            pr = json.loads(d.read_text())
        except Exception:
            continue
        cfg = {}
        if (d.parent / "config.json").exists():
            cfg = json.loads((d.parent / "config.json").read_text())
        ck = [p.name for p in d.parent.glob("ckpt_*.pt")]
        out.append({"name": d.parent.name, "progress": pr, "config": cfg, "checkpoints": ck,
                    "alive": _alive(pr.get("pid", -1)) if pr.get("status") == "running" else False})
    return out


def run_log(name: str, tail: int = 4000) -> list[dict]:
    p = paths.RUNS / _name(name) / "log.jsonl"
    if not p.exists():
        return []
    lines = p.read_text().splitlines()[-tail:]
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out
