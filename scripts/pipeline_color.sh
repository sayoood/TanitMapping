#!/usr/bin/env bash
# Road-surface colour map (Stage 1c) on the compute host.
# Waits until the main pipeline has measured latency (so that benchmark runs on a quiet GPU) and until the colour
# targets are built, then trains the colour head on top of the Mode-1 checkpoint and evaluates it.
#
#   setsid nohup bash scripts/pipeline_color.sh < /dev/null > ../../logs/color.out 2>&1 &
set -u
cd "$(dirname "$0")/.."
PY=../../venv/bin/python
LOG=../../logs/color.log
RUN=${RUN:-color_v1}
log() { echo "$(date -Is) $*" | tee -a "$LOG"; }
step() { log "START $*"; if "$@" >> "$LOG" 2>&1; then log "OK    $*"; else log "FAIL  $*"; fi; }
mem_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
# one GPU training at a time (the GPU is time-shared), and only with headroom (the Mode-1 batch trains in the same
# window): an OOM on this host could kill a running job or a co-hosted service
gate() {
  while pgrep -f "python scripts/train/train_" > /dev/null || [ "$(mem_gb)" -lt "${MIN_GB:-18}" ]; do sleep 120; done
}

log "color: waiting for the latency benchmark of the main pipeline and for the colour targets"
while ! grep -q "\(OK\|FAIL\) .*bench_latency" ../../logs/pipeline.log 2>/dev/null; do sleep 300; done
while pgrep -f "^../../venv/bin/python scripts/data/build_colormap.py" > /dev/null; do sleep 300; done

gate
step "$PY" scripts/train/train_color.py --run "$RUN" --init runs/m1_v1/ckpt_best.pt --steps 12000
step "$PY" scripts/eval/eval_color.py --ckpt "runs/$RUN/ckpt_best.pt" --name "$RUN"
(cd paper && step bash build.sh)
log "color: done"
