#!/usr/bin/env bash
# Mode-1 improvement batch (review of 2026-12-06), on the compute host, before the ablations.
#   0  probes on the existing model: input scale 1 / 1.25 / 1.5 and post-hoc logit biases (inference only)
#   1-5 one change each, trained on the main run's LR schedule up to --stop-at, compared on the held-out train clips
#       with the main run's snapshot at that step:
#       band (ground band stretched to full rows), scale (wider scale range), rare (heavier rare classes, per-frame
#       Dice), unfreeze (all backbone stages trainable), hires (1.25x input)
#   6  a full run (m1_v2) combining every change that gained > 0.005 mIoU, then its hold-out score
# Starts after the main pipeline's latency benchmark (quiet GPU for that measurement).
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

log "m1batch: waiting for the latency benchmark of the main pipeline"
while ! grep -q "\(OK\|FAIL\) .*bench_latency" ../../logs/pipeline.log 2>/dev/null; do sleep 300; done

PRIOR="$R/prior_v1/ckpt_best.pt"
step "$PY" scripts/eval/run_eval.py --suite holdout_scale --ckpt runs/m1_v1/ckpt_best.pt --name m1_v1
step "$PY" scripts/eval/run_eval.py --suite holdout --ckpt runs/m1_v1/ckpt_best.pt --name m1_v1
step "$PY" scripts/eval/run_eval.py --suite holdout --ckpt "runs/m1_v1/ckpt_s$STOP.pt" --name "m1_v1_s$STOP"
step "$PY" scripts/eval/fit_logit_bias.py --ckpt runs/m1_v1/ckpt_best.pt --name m1_v1

run_exp() {
  local run=$1; shift
  step "$PY" scripts/train/train_m1.py --run "$run" --steps 40000 --stop-at "$STOP" --snapshot-every 0 \
    --init-bev "$PRIOR" "$@"
  step "$PY" scripts/eval/run_eval.py --suite holdout --ckpt "runs/$run/ckpt_s$STOP.pt" --name "${run}_s$STOP"
}
run_exp m1x_band --band stretch
run_exp m1x_scale --scale-range 0.8,1.25 --virt-widths 768,896,1024
run_exp m1x_rare --cw-cap 10 --dice-per-frame
run_exp m1x_unfreeze --freeze-stages 0
run_exp m1x_hires --in-scale 1.25

FLAGS=$("$PY" scripts/eval/choose_m1_combo.py --stop "$STOP" 2>> "$LOG")
log "m1batch: combined recipe -> $FLAGS"
if [ -n "$FLAGS" ] && [ "$FLAGS" != "none" ]; then
  # shellcheck disable=SC2086
  step "$PY" scripts/train/train_m1.py --run m1_v2 --steps 40000 --init-bev "$PRIOR" $FLAGS
  step "$PY" scripts/eval/run_eval.py --suite holdout --ckpt runs/m1_v2/ckpt_best.pt --name m1_v2
  step "$PY" scripts/eval/fit_logit_bias.py --ckpt runs/m1_v2/ckpt_best.pt --name m1_v2
fi
log "m1batch: done"
