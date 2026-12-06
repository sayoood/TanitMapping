#!/usr/bin/env bash
# Orchestrates everything after Stage-1 training on the compute host (thor3):
#   wait for Mode 1 -> start Mode-2 training -> Mode-1 evaluations (properties, core, agnostic, real cameras,
#   odometry sweep for Mode 3) -> wait for Mode 2 -> Mode-2 evaluations -> idle-GPU latency benchmark ->
#   paper results + build -> overlay videos.
#
#   M1=m1_v1 M2=m2_v1 setsid nohup bash scripts/pipeline_after_m1.sh < /dev/null > ../../logs/pipeline.out 2>&1 &
#
# Every step logs to ../../logs/pipeline.log; a failed step is logged and the pipeline continues.
set -u
cd "$(dirname "$0")/.."
PY=../../venv/bin/python
R=../../runs
M1=${M1:-m1_v1}
M2=${M2:-m2_v1}
M2_STEPS=${M2_STEPS:-15000}
LOG=../../logs/pipeline.log

log() { echo "$(date -Is) $*" | tee -a "$LOG"; }
wait_done() { while ! grep -q '"status": "done"' "$R/$1/progress.json" 2>/dev/null; do sleep 120; done; }
step() { log "START $*"; if "$@" >> "$LOG" 2>&1; then log "OK    $*"; else log "FAIL  $*"; fi; }

log "pipeline: waiting for $M1"
wait_done "$M1"
log "$M1 done; launching Mode-2 training $M2 ($M2_STEPS steps)"
setsid nohup "$PY" scripts/train/train_m2.py --run "$M2" --init "$R/$M1/ckpt_best.pt" --steps "$M2_STEPS" \
  < /dev/null > "../../logs/$M2.log" 2>&1 &

step "$PY" tests/test_agnostic_props.py --ckpt "runs/$M1/ckpt_best.pt" --name "$M1"
step "$PY" scripts/eval/run_eval.py --suite core --ckpt "runs/$M1/ckpt_best.pt" --name "$M1"
step "$PY" scripts/eval/run_eval.py --suite agnostic --ckpt "runs/$M1/ckpt_best.pt" --name "$M1"
step "$PY" scripts/eval/run_eval.py --suite realcams --ckpt "runs/$M1/ckpt_best.pt" --name "$M1"
step "$PY" scripts/eval/run_eval.py --suite odo_sweep --ckpt "runs/$M1/ckpt_best.pt" --name "$M1"
(cd paper && step bash build.sh)

log "pipeline: waiting for $M2"
wait_done "$M2"
step "$PY" scripts/eval/run_eval.py --suite core --ckpt "runs/$M2/ckpt_best.pt" --name "$M2"
step "$PY" scripts/eval/run_eval.py --suite odo_sweep --ckpt "runs/$M2/ckpt_best.pt" --name "$M2"
step "$PY" scripts/eval/run_eval.py --suite realcams --ckpt "runs/$M2/ckpt_best.pt" --name "$M2"
step "$PY" scripts/eval/bench_latency.py --ckpt "runs/$M2/ckpt_best.pt" --name "$M2"
(cd paper && step bash build.sh)

# overlay videos for three evaluation clips with saved predictions (first, middle, last)
CLIPS=$(ls "$R/eval/core/$M1/preds" 2>/dev/null | sed 's/\.npz$//' | awk 'NR==1{a=$0} {b[NR]=$0} END{print a, b[int(NR/2)+1], b[NR]}')
for c in $CLIPS; do step "$PY" scripts/viz/render_video.py --clip "$c" --src core; done
step "$PY" scripts/viz/explainer_video.py
log "pipeline: done"
