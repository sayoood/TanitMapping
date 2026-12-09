#!/usr/bin/env bash
# Semantic-map improvements (2026-12-09), queued behind colour v4 and the core re-evaluation:
#   1. temperature scaling of m1_v1, fitted on held-out train clips (scripts/eval/fit_temperature.py), and the core
#      evaluation of Mode 1 + Mode 3 with it (Mode 3 weighs and pools the Mode-1 probabilities)
#   2. m2_v2: Mode 2 trained on from m2_v1 for 15k steps with the thin-class tolerance soft-F1 loss (--w-thin), next
#      to the evaluation of step 1; then its core and real-camera evaluations
#
#   setsid nohup bash scripts/pipeline_sem.sh < /dev/null > ../../logs/sem.out 2>&1 &
set -u
cd "$(dirname "$0")/.."
PY=../../venv/bin/python
LOG=../../logs/sem.log
R=../../runs
POLL=${POLL:-120}
M2_STEPS=${M2_STEPS:-15000}
W_THIN=${W_THIN:-0.5}
# colour v4 has finished when color.log holds one more "color: done" line than at the start of this script
ndone() { local n; n=$(grep -c "color: done" ../../logs/color.log 2>/dev/null); echo "${n:-0}"; }
COLOR_DONE_BEFORE=${COLOR_DONE_BEFORE:-$(ndone)}
log() { echo "$(date -Is) $*" | tee -a "$LOG"; }
step() { log "START $*"; if "$@" >> "$LOG" 2>&1; then log "OK    $*"; else log "FAIL  $*"; fi; }
mem_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
gate() {
  while pgrep -f "python scripts/train/train_" > /dev/null || [ "$(mem_gb)" -lt "${MIN_GB:-18}" ]; do sleep "$POLL"; done
}

log "sem: waiting for colour v4 (color.log done lines > $COLOR_DONE_BEFORE) and the core re-evaluation"
while [ "$(ndone)" -le "$COLOR_DONE_BEFORE" ]; do sleep 300; done
while ! grep -q "core_rerun: done" ../../logs/core_rerun.log 2>/dev/null; do sleep 300; done

step "$PY" scripts/eval/fit_temperature.py --ckpt runs/m1_v1/ckpt_best.pt --name m1_v1 --write runs/m1_v1_T
gate
log "START train m2_v2 (from m2_v1, w_thin $W_THIN, $M2_STEPS steps)"
"$PY" scripts/train/train_m2.py --run m2_v2 --init "$R/m1_v1/ckpt_best.pt" --init-m2 "$R/m2_v1/ckpt_best.pt" \
  --w-thin "$W_THIN" --steps "$M2_STEPS" --lr 1e-4 > ../../logs/m2_v2.out 2>&1 &
TRAIN=$!
if [ -f "$R/m1_v1_T/ckpt_best.pt" ]; then
  step "$PY" scripts/eval/run_eval.py --suite core --ckpt runs/m1_v1_T/ckpt_best.pt --name m1_v1_T
fi
if wait "$TRAIN"; then log "OK    train m2_v2"; else log "FAIL  train m2_v2"; fi
if [ -f "$R/m2_v2/ckpt_best.pt" ]; then
  step "$PY" scripts/eval/run_eval.py --suite core --ckpt runs/m2_v2/ckpt_best.pt --name m2_v2
  step "$PY" scripts/eval/run_eval.py --suite realcams --ckpt runs/m2_v2/ckpt_best.pt --name m2_v2
fi
log "sem: done"
