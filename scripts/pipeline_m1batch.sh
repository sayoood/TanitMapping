#!/usr/bin/env bash
# Mode-1 improvement batch (review of 2026-12-06), on the compute host, before the ablations.
#   0  probes on the existing model: input scale 1 / 1.25 / 1.5 and post-hoc logit biases (inference only)
#   1-8 one change each, trained on the main run's LR schedule up to --stop-at, compared on the held-out train clips
#       with the main run's snapshot at that step:
#       band (ground band stretched to full rows), scale (wider scale range), rare (heavier rare classes, per-frame
#       Dice), unfreeze (all backbone stages trainable), hires (1.25x input), lift02 (stride-4 features lifted to the
#       0.2 m grid for x < 40 m), convs (DINOv3 ConvNeXt-S backbone), 1080 (1.25x input resampled from the native
#       1920-px ground band instead of the 960-px packs: real detail rather than upsampling)
#   9  a full run (m1_v2) combining every change that gained > 0.005 mIoU and fits the latency budget
#      (scripts/eval/choose_m1_combo.py), then its hold-out score
# The probes start at once.  Trainings start only when no other training runs and enough memory is free (the GPU is
# time-shared: two trainings side by side only split it), so the first one follows the Mode-2 training of the main
# pipeline, next to that pipeline's Mode-2 evaluations; the main pipeline's latency benchmark pauses it while it
# measures.  The colour pipeline trains in the same window.
#
#   STOP=16000 setsid nohup bash scripts/pipeline_m1batch.sh < /dev/null > ../../logs/m1batch.out 2>&1 &
set -u
cd "$(dirname "$0")/.."
PY=../../venv/bin/python
R=../../runs
STOP=${STOP:-16000}
LOG=../../logs/m1batch.log
log() { echo "$(date -Is) $*" | tee -a "$LOG"; }
step() { log "START $*"; if "$@" >> "$LOG" 2>&1; then log "OK    $*"; else log "FAIL  $*"; fi; }
mem_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
# one GPU training at a time, and only with headroom: an OOM on this host could kill a running job or a co-hosted
# service
gate() {
  local said=0
  while pgrep -f "python scripts/train/train_" > /dev/null || [ "$(mem_gb)" -lt "${MIN_GB:-18}" ]; do
    [ $said = 0 ] && log "m1batch: waiting for another training to end / free memory ($(mem_gb) GB available)"
    said=1; sleep 120
  done
}

PRIOR="$R/prior_v1/ckpt_best.pt"
step "$PY" scripts/eval/run_eval.py --suite holdout_scale --ckpt runs/m1_v1/ckpt_best.pt --name m1_v1
step "$PY" scripts/eval/run_eval.py --suite holdout --ckpt runs/m1_v1/ckpt_best.pt --name m1_v1
step "$PY" scripts/eval/run_eval.py --suite holdout --ckpt "runs/m1_v1/ckpt_s$STOP.pt" --name "m1_v1_s$STOP"
step "$PY" scripts/eval/fit_logit_bias.py --ckpt runs/m1_v1/ckpt_best.pt --name m1_v1

run_exp() {
  local run=$1; shift
  gate
  step "$PY" scripts/train/train_m1.py --run "$run" --steps 40000 --stop-at "$STOP" --snapshot-every 0 \
    --init-bev "$PRIOR" "$@"
  step "$PY" scripts/eval/run_eval.py --suite holdout --ckpt "runs/$run/ckpt_s$STOP.pt" --name "${run}_s$STOP"
}
run_exp m1x_band --band stretch
run_exp m1x_scale --scale-range 0.8,1.25 --virt-widths 768,896,1024
run_exp m1x_rare --cw-cap 10 --dice-per-frame
run_exp m1x_unfreeze --freeze-stages 0
run_exp m1x_hires --in-scale 1.25
run_exp m1x_lift02 --near02 40
run_exp m1x_convs --backbone dinov3_convnext_small
# the native-resolution packs (scripts/data/fetch_frames.py --res 1080) must be complete
while pgrep -f "fetch_frames.py --res 1080" > /dev/null; do sleep 300; done
grep -q "^DONE" ../../logs/fetch_b1080.out 2>/dev/null || log "m1batch: WARNING the 1080 fetch did not report DONE"
run_exp m1x_1080 --source b1080 --in-scale 1.25

# the latency guard needs the main run's measured deploy latency
while ! grep -q "\(OK\|FAIL\) .*bench_latency" ../../logs/pipeline.log 2>/dev/null; do sleep 300; done
FLAGS=$("$PY" scripts/eval/choose_m1_combo.py --stop "$STOP" 2>> "$LOG")
log "m1batch: combined recipe -> $FLAGS"
if [ -n "$FLAGS" ] && [ "$FLAGS" != "none" ]; then
  gate
  # shellcheck disable=SC2086
  step "$PY" scripts/train/train_m1.py --run m1_v2 --steps 40000 --init-bev "$PRIOR" $FLAGS
  step "$PY" scripts/eval/run_eval.py --suite holdout --ckpt runs/m1_v2/ckpt_best.pt --name m1_v2
  step "$PY" scripts/eval/fit_logit_bias.py --ckpt runs/m1_v2/ckpt_best.pt --name m1_v2
fi
log "m1batch: done"
