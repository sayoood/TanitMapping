#!/usr/bin/env bash
# Second model generation on the compute host, after the Mode-1 improvement batch (scripts/pipeline_m1batch.sh):
#   m1_v2 (the combined recipe) -> its full evaluation (properties, core, agnostic, real cameras, odometry sweep)
#   -> Mode-2 retraining on it (m2_v2, the recipe of m2_v1) -> Mode-2 evaluations -> latency benchmark of the
#   Mode-2 checkpoint (Mode 1 + Mode 2, TensorRT) -> paper build.
# Runs before the ablations (scripts/pipeline_ablations.sh waits for "v2: done").  Without m1_v2 (no change was
# kept, or its training failed) it logs that and finishes.  Steps run one after another (no training next to an
# evaluation): the larger recipes need more memory, and an OOM on this host could take down the other project's
# vLLM.
#
#   setsid nohup bash scripts/pipeline_v2.sh < /dev/null > ../../logs/v2.out 2>&1 &
set -u
cd "$(dirname "$0")/.."
PY=../../venv/bin/python
R=../../runs
M1=${M1:-m1_v2}
M2=${M2:-m2_v2}
M2_STEPS=${M2_STEPS:-15000}
LOG=../../logs/v2.log
log() { echo "$(date -Is) $*" | tee -a "$LOG"; }
step() { log "START $*"; if "$@" >> "$LOG" 2>&1; then log "OK    $*"; else log "FAIL  $*"; fi; }
mem_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
gate() {
  while pgrep -f "scripts/train/train_" > /dev/null || [ "$(mem_gb)" -lt "${MIN_GB:-18}" ]; do sleep 120; done
}

log "v2: waiting for the Mode-1 improvement batch"
while ! grep -q "m1batch: done" ../../logs/m1batch.log 2>/dev/null; do sleep 300; done
if ! grep -q '"status": "done"' "$R/$M1/progress.json" 2>/dev/null; then
  log "v2: no finished $M1 (no change kept, or its training failed): nothing to do"
  log "v2: done"
  exit 0
fi

step "$PY" tests/test_agnostic_props.py --ckpt "runs/$M1/ckpt_best.pt" --name "$M1"
for suite in core agnostic realcams odo_sweep; do
  step "$PY" scripts/eval/run_eval.py --suite "$suite" --ckpt "runs/$M1/ckpt_best.pt" --name "$M1"
done
(cd paper && step bash build.sh)

gate
step "$PY" scripts/train/train_m2.py --run "$M2" --init "$R/$M1/ckpt_best.pt" --steps "$M2_STEPS"
for suite in core odo_sweep realcams; do
  step "$PY" scripts/eval/run_eval.py --suite "$suite" --ckpt "runs/$M2/ckpt_best.pt" --name "$M2"
done
step "$PY" scripts/eval/bench_latency.py --ckpt "runs/$M2/ckpt_best.pt" --name "$M2"
(cd paper && step bash build.sh)
log "v2: done"
