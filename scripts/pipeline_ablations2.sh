#!/usr/bin/env bash
# Geometry ablations on the compute host, after the first ablation pipeline (scripts/pipeline_ablations.sh).
# Same protocol: the main run's LR schedule (--steps 40000), stopped at --stop-at, compared with the main run's
# snapshot at that step.  Both runs start from the Stage-0 map prior, like the main run, so one factor changes:
#   A3  m1_nojfe   : no Jacobian Footprint Encoding (px/m descriptor entries and coverage density constant)
#   A4  m1_metricz : fixed metric height hypotheses instead of elevation angles
# Evaluated with the camera-agnosticism suite and the real 1/3/7-camera suite (Mode 1 only), together with the
# matched snapshots of m1_v1 and m1_noprior.
#
#   STOP=16000 setsid nohup bash scripts/pipeline_ablations2.sh < /dev/null > ../../logs/ablations2.out 2>&1 &
set -u
cd "$(dirname "$0")/.."
PY=../../venv/bin/python
R=../../runs
STOP=${STOP:-16000}
LOG=../../logs/ablations2.log
log() { echo "$(date -Is) $*" | tee -a "$LOG"; }
step() { log "START $*"; if "$@" >> "$LOG" 2>&1; then log "OK    $*"; else log "FAIL  $*"; fi; }

log "ablations2: waiting for the first ablation pipeline"
while ! grep -q "ablations: done" ../../logs/ablations.log 2>/dev/null; do sleep 300; done

PRIOR="$R/prior_v1/ckpt_best.pt"
step "$PY" scripts/train/train_m1.py --run m1_nojfe --steps 40000 --stop-at "$STOP" --snapshot-every 0 \
  --init-bev "$PRIOR" --no-jfe
step "$PY" scripts/train/train_m1.py --run m1_metricz --steps 40000 --stop-at "$STOP" --snapshot-every 0 \
  --init-bev "$PRIOR" --anchors metric

S="ckpt_s$STOP.pt"
for run in m1_v1 m1_nojfe m1_metricz m1_noprior; do
  step "$PY" scripts/eval/run_eval.py --suite agnostic --ckpt "runs/$run/$S" --name "${run}_s$STOP"
  step "$PY" scripts/eval/run_eval.py --suite realcams --ckpt "runs/$run/$S" --name "${run}_s$STOP" \
    --override '{"modes": ["m1"]}'
done
(cd paper && step bash build.sh)
log "ablations2: done"
