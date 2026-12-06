#!/usr/bin/env bash
# Ablations on the compute host, after the main pipeline (scripts/pipeline_after_m1.sh) and the trainings of the
# Mode-1 improvement batch (scripts/pipeline_m1batch.sh) and of the second model generation (scripts/pipeline_v2.sh).
# Each run's evaluations run next to the following training; scripts/pipeline_ablations2.sh starts its trainings once
# these are done ("ablations: trainings done").
# They ablate components of the first recipe (m1_v1), so they are compared with m1_v1 snapshots.
# All runs use the main run's LR schedule (--steps 40000) and stop at the same step (--stop-at), so they are
# compared with the main run's snapshot at that step:
#   A1  m1_noprior : no Stage-0 map prior (BEV network from scratch)       -> data efficiency of the prior
#   A2  m1_rigA    : trained on mounting variant A only, tested on A and B  -> real cross-rig generalisation
#
#   STOP=16000 setsid nohup bash scripts/pipeline_ablations.sh < /dev/null > ../../logs/ablations.out 2>&1 &
set -u
cd "$(dirname "$0")/.."
PY=../../venv/bin/python
R=../../runs
STOP=${STOP:-16000}
LOG=../../logs/ablations.log
log() { echo "$(date -Is) $*" | tee -a "$LOG"; }
step() { log "START $*"; if "$@" >> "$LOG" 2>&1; then log "OK    $*"; else log "FAIL  $*"; fi; }
mem_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
# one training at a time (the GPU is time-shared: two side by side only split it), and only with memory headroom
gate() {
  while pgrep -f "python scripts/train/train_" > /dev/null || [ "$(mem_gb)" -lt "${MIN_GB:-18}" ]; do sleep 120; done
}
# evaluations run next to the trainings (they are partly CPU-bound), at most MAX_EVAL at once; DataLoader workers
# share their command line, so only processes whose parent is not an evaluation count
n_evals() {
  ps -eo pid=,ppid=,args= | awk '$3 ~ /python$/ && $4 == "scripts/eval/run_eval.py" {p[$1] = $2}
    END {n = 0; for (i in p) if (!(p[i] in p)) n++; print n}'
}
eval_gate() { while [ "$(n_evals)" -ge "${MAX_EVAL:-2}" ]; do sleep 60; done; }

log "ablations: waiting for the main pipeline and the trainings of the Mode-1 batch and the v2 models"
while ! grep -q "pipeline: done" ../../logs/pipeline.log 2>/dev/null; do sleep 300; done
while ! grep -q "v2: trainings done\|v2: done" ../../logs/v2.log 2>/dev/null; do sleep 300; done

S="ckpt_s$STOP.pt"
xrig() {
  local run=$1 suite
  for suite in xrig_A xrig_B; do
    eval_gate
    step "$PY" scripts/eval/run_eval.py --suite "$suite" --ckpt "runs/$run/$S" --name "${run}_s$STOP"
  done
}
xrig m1_v1 &
gate
step "$PY" scripts/train/train_m1.py --run m1_noprior --steps 40000 --stop-at "$STOP" --snapshot-every 0
xrig m1_noprior &
gate
step "$PY" scripts/train/train_m1.py --run m1_rigA --steps 40000 --stop-at "$STOP" --snapshot-every 0 \
  --rig-filter A --init-bev "$R/prior_v1/ckpt_best.pt"
log "ablations: trainings done"
xrig m1_rigA &
wait
(cd paper && step bash build.sh)
log "ablations: done"
