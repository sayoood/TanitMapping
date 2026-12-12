#!/usr/bin/env bash
# Mode 2 with native-resolution input (m2_v4), continued from m2_v3.
# m2_v3 trained and was scored on the 960x540 packs, its Mode-1 base m1_v2 on the native 1080p band.  Here half of
# the batches come from the band packs (training clips keep every 4th row: windows at 0.4 s), half from the 960
# packs (0.1-0.3 s), so the memory keeps its 10 Hz behaviour while the network gets the native detail.  The
# checkpoint reads the native band.  Then the core suite (native input) and the real rigs (960 packs, the only
# source of the side and rear cameras).
#
#   STEPS=30000 setsid nohup bash scripts/pipeline_m2_native.sh < /dev/null > ../../logs/m2_native.out 2>&1 &
set -u
cd "$(dirname "$0")/.."
PY=../../venv/bin/python
R=../../runs
RUN=${RUN:-m2_v4}
STEPS=${STEPS:-30000}
LOG=${LOG:-../../logs/m2_native.log}
log() { echo "$(date -Is) $*" | tee -a "$LOG"; }
step() { log "START $*"; if "$@" >> "$LOG" 2>&1; then log "OK    $*"; else log "FAIL  $*"; return 1; fi; }
mem_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
eval_gate() { while [ "$(mem_gb)" -lt "${EVAL_GB:-14}" ]; do sleep 60; done; }

while pgrep -f "python scripts/train/train_" > /dev/null || [ "$(mem_gb)" -lt "${TRAIN_GB:-38}" ]; do sleep 120; done
step "$PY" scripts/train/train_m2.py --run "$RUN" --init "$R/m1_v2/ckpt_best.pt" --init-m2 "$R/m2_v3/ckpt_best.pt" \
  --p-native "${P_NATIVE:-0.5}" --steps "$STEPS" --bs 2 --len 4 --chunks 4 --w-thin 0.5 --lr 1e-4 --workers 4 || exit 1
for suite in core realcams; do
  eval_gate
  step "$PY" scripts/eval/run_eval.py --suite "$suite" --ckpt "runs/$RUN/ckpt_best.pt" --name "$RUN"
done
log "m2_native: done"
