#!/usr/bin/env bash
# Geometry ablations on the compute host, after the trainings of the first ablation pipeline
# (scripts/pipeline_ablations.sh); each run's evaluations run next to the following training.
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

log "ablations2: waiting for the trainings of the first ablation pipeline"
while ! grep -q "ablations: trainings done\|ablations: done" ../../logs/ablations.log 2>/dev/null; do sleep 300; done

PRIOR="$R/prior_v1/ckpt_best.pt"
S="ckpt_s$STOP.pt"
evals() {
  local run=$1
  eval_gate
  step "$PY" scripts/eval/run_eval.py --suite agnostic --ckpt "runs/$run/$S" --name "${run}_s$STOP"
  eval_gate
  step "$PY" scripts/eval/run_eval.py --suite realcams --ckpt "runs/$run/$S" --name "${run}_s$STOP" \
    --override '{"modes": ["m1"]}'
}
# the snapshots of m1_v1 and m1_noprior exist already
(evals m1_v1; evals m1_noprior) &
gate
step "$PY" scripts/train/train_m1.py --run m1_nojfe --steps 40000 --stop-at "$STOP" --snapshot-every 0 \
  --init-bev "$PRIOR" --no-jfe
evals m1_nojfe &
gate
step "$PY" scripts/train/train_m1.py --run m1_metricz --steps 40000 --stop-at "$STOP" --snapshot-every 0 \
  --init-bev "$PRIOR" --anchors metric
evals m1_metricz &
wait
(cd paper && step bash build.sh)
log "ablations2: done"
