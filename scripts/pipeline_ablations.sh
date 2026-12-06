#!/usr/bin/env bash
# Ablations on the compute host, after the main pipeline (scripts/pipeline_after_m1.sh), the Mode-1 improvement
# batch (scripts/pipeline_m1batch.sh) and the second model generation (scripts/pipeline_v2.sh) have finished.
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

log "ablations: waiting for the main pipeline, the Mode-1 improvement batch and the v2 models"
while ! grep -q "pipeline: done" ../../logs/pipeline.log 2>/dev/null; do sleep 300; done
while ! grep -q "m1batch: done" ../../logs/m1batch.log 2>/dev/null; do sleep 300; done
while ! grep -q "v2: done" ../../logs/v2.log 2>/dev/null; do sleep 300; done

step "$PY" scripts/train/train_m1.py --run m1_noprior --steps 40000 --stop-at "$STOP" --snapshot-every 0
step "$PY" scripts/train/train_m1.py --run m1_rigA --steps 40000 --stop-at "$STOP" --snapshot-every 0 \
  --rig-filter A --init-bev "$R/prior_v1/ckpt_best.pt"

S="ckpt_s$STOP.pt"
for run in m1_v1 m1_noprior m1_rigA; do
  for suite in xrig_A xrig_B; do
    step "$PY" scripts/eval/run_eval.py --suite "$suite" --ckpt "runs/$run/$S" --name "${run}_s$STOP"
  done
done
(cd paper && step bash build.sh)
log "ablations: done"
