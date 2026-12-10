#!/usr/bin/env bash
# Mode-1 long run and recipe tests, after the colour pipeline.
# First (LONG_STEPS > 0), the long run m1_v2: all training clips, the combined recipe below, LONG_STEPS steps on its
# own cosine schedule (m1_v1: 40k), snapshots every quarter.  It is scored on the hold-out set at half and full
# length and on the core suite (ckpt_best).
# Next (M2_STEPS > 0), Mode 2 on top of m1_v2: m2_v3, from m1_v2's best checkpoint with the thin-class loss, scored
# on the core and real-rig suites.  8 frames per step (2 sequences x 4-frame chunks, 4 chunks) instead of m2_v2's
# 18 (3 x 6): m1_v2's frames take twice m1_v1's memory, and 8 frames is what m1_v2 itself trains with.
# RESUME_LONG_PID=<pid of a running m1_v2 training> restarts this queue around that run (to change what follows
# it): the re-scores and the smoke, which ran in the first start, are skipped, and the queue waits for that pid.
# Then the 16k tests.  Same protocol as the ablations: m1_v1's LR schedule (--steps 40000) stopped at --stop-at,
# from the Stage-0 map prior, compared with m1_v1's snapshot at that step.
#   m1r_seed1 : m1_v1's recipe with seed 1 (run-to-run noise)
#   m1r_pv03  : 30 % virtual camera renders instead of 70 %
#   m1r_half  : half of the training clips (data-scaling test)
#   m1r_combo : 1080p ground band at 1.25x, ConvNeXt-S, no Jacobian footprint encoding, thin-class loss 0.5
# Scored on the hold-out clips at every 10th frame (a larger selection set than the suite's every 30th frame);
# eval names <run>_fs10_s<step> stay out of the main tables.  The virtual-share and combined runs are also scored
# on the camera-agnosticism suite.  The baselines (m1_v1 at 16k and 40k, m1x_1080 and m1_nojfe at 16k) are
# re-scored the same way, with the current runner (tolerance F1).
#
#   WAIT_PID=<colour pipeline pid> LONG_STEPS=80000 M2_STEPS=30000 setsid nohup bash scripts/pipeline_recipe.sh \
#     < /dev/null > ../../logs/recipe.out 2>&1 &
set -u
cd "$(dirname "$0")/.."
PY=../../venv/bin/python
R=../../runs
STOP=${STOP:-16000}
LOG=../../logs/recipe.log
log() { echo "$(date -Is) $*" | tee -a "$LOG"; }
step() { log "START $*"; if "$@" >> "$LOG" 2>&1; then log "OK    $*"; else log "FAIL  $*"; return 1; fi; }
mem_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
# one training at a time, and only with memory headroom: the GPU shares the host memory, and the combined recipe
# (1080p band + ConvNeXt-S) needs about twice what m1_v1 needs
gate() {
  local need=$1
  while pgrep -f "python scripts/train/train_" > /dev/null || [ "$(mem_gb)" -lt "$need" ]; do sleep 120; done
}
# evaluations run next to the trainings, at most MAX_EVAL at once and only with EVAL_GB free; DataLoader workers
# share their command line, so only processes whose parent is not an evaluation count
n_evals() {
  ps -eo pid=,ppid=,args= | awk '$3 ~ /python$/ && $4 == "scripts/eval/run_eval.py" {p[$1] = $2}
    END {n = 0; for (i in p) if (!(p[i] in p)) n++; print n}'
}
eval_gate() { while [ "$(n_evals)" -ge "${MAX_EVAL:-2}" ] || [ "$(mem_gb)" -lt "${EVAL_GB:-14}" ]; do sleep 60; done; }

if [ -n "${WAIT_PID:-}" ]; then
  log "recipe: waiting for the colour pipeline (pid $WAIT_PID)"
  while kill -0 "$WAIT_PID" 2> /dev/null; do sleep 120; done
fi
log "recipe: start"

PRIOR="$R/prior_v1/ckpt_best.pt"
S="ckpt_s$STOP.pt"
FS='{"frame_stride": 10}'
hold() { eval_gate; step "$PY" scripts/eval/run_eval.py --suite holdout --ckpt "$1" --name "$2" --override "$FS"; }
agn() { eval_gate; step "$PY" scripts/eval/run_eval.py --suite agnostic --ckpt "$1" --name "$2"; }
train() {
  local run=$1 need=$2
  shift 2
  gate "$need"
  step "$PY" scripts/train/train_m1.py --run "$run" --steps 40000 --stop-at "$STOP" --snapshot-every 0 \
    --init-bev "$PRIOR" "$@"
}

RESUME=${RESUME_LONG_PID:-}
NEW_OK=1
if [ -z "$RESUME" ]; then
  (hold "runs/m1_v1/$S" "m1_v1_fs10_s$STOP"; hold runs/m1_v1/ckpt_s40000.pt m1_v1_fs10_s40000
   hold "runs/m1x_1080/$S" "m1x_1080_fs10_s$STOP"; hold "runs/m1_nojfe/$S" "m1_nojfe_fs10_s$STOP") &

  # the two new options (--clip-frac, --w-thin) for three steps; the combined recipe's other options ran before
  gate 18
  if step "$PY" scripts/train/train_m1.py --run m1r_smoke --steps 40000 --stop-at 3 --snapshot-every 0 --workers 2 \
      --init-bev "$PRIOR" --clip-frac 0.5 --w-thin 0.5; then
    log "recipe: smoke ok, $(grep -o '"train_clips": [0-9]*' "$R/m1r_smoke/log.jsonl" | head -n 1)"
  else
    NEW_OK=0
    log "recipe: smoke FAILED, skipping m1r_half and m1r_combo"
  fi
  rm -rf "${R:?}/m1r_smoke"
else
  log "recipe: resumed around the running m1_v2 (pid $RESUME); re-scores and smoke ran in the first start"
fi

COMBO=(--source b1080 --in-scale 1.25 --backbone dinov3_convnext_small --no-jfe --w-thin 0.5)
LONG_STEPS=${LONG_STEPS:-0}
if [ "$LONG_STEPS" -gt 0 ] && [ "$NEW_OK" = 1 ]; then
  Q=$((LONG_STEPS / 4))
  LONG_OK=1
  if [ -n "$RESUME" ]; then
    while kill -0 "$RESUME" 2> /dev/null; do sleep 120; done
    if [ -f "$R/m1_v2/ckpt_s$LONG_STEPS.pt" ]; then
      log "OK    m1_v2 (pid $RESUME) reached $LONG_STEPS steps"
    else
      log "FAIL  m1_v2 (pid $RESUME) ended before $LONG_STEPS steps"
      LONG_OK=0
    fi
  else
    gate "${COMBO_GB:-38}"
    step "$PY" scripts/train/train_m1.py --run m1_v2 --steps "$LONG_STEPS" --snapshot-every "$Q" \
      --init-bev "$PRIOR" "${COMBO[@]}" || LONG_OK=0
  fi
  (hold "runs/m1_v2/ckpt_s$((2 * Q)).pt" "m1_v2_fs10_s$((2 * Q))"
   hold "runs/m1_v2/ckpt_s$LONG_STEPS.pt" "m1_v2_fs10_s$LONG_STEPS"
   eval_gate
   step "$PY" scripts/eval/run_eval.py --suite core --ckpt runs/m1_v2/ckpt_best.pt --name m1_v2) &
  log "recipe: long run done"

  M2_STEPS=${M2_STEPS:-0}
  if [ "$M2_STEPS" -gt 0 ] && [ "$LONG_OK" = 1 ]; then
    gate "${COMBO_GB:-38}"
    if step "$PY" scripts/train/train_m2.py --run m2_v3 --init "$R/m1_v2/ckpt_best.pt" --steps "$M2_STEPS" \
        --bs 2 --len 4 --chunks 4 --w-thin 0.5; then
      (eval_gate
       step "$PY" scripts/eval/run_eval.py --suite core --ckpt runs/m2_v3/ckpt_best.pt --name m2_v3
       eval_gate
       step "$PY" scripts/eval/run_eval.py --suite realcams --ckpt runs/m2_v3/ckpt_best.pt --name m2_v3) &
    fi
    log "recipe: Mode 2 on m1_v2 done"
  fi
fi

train m1r_seed1 18 --seed 1
hold "runs/m1r_seed1/$S" "m1r_seed1_fs10_s$STOP" &

train m1r_pv03 18 --p-virtual 0.3
(hold "runs/m1r_pv03/$S" "m1r_pv03_fs10_s$STOP"; agn "runs/m1r_pv03/$S" "m1r_pv03_s$STOP") &

if [ "$NEW_OK" = 1 ]; then
  train m1r_half 18 --clip-frac 0.5
  hold "runs/m1r_half/$S" "m1r_half_fs10_s$STOP" &

  train m1r_combo "${COMBO_GB:-38}" "${COMBO[@]}"
  (hold "runs/m1r_combo/$S" "m1r_combo_fs10_s$STOP"; agn "runs/m1r_combo/$S" "m1r_combo_s$STOP") &
fi
wait
log "recipe: done"
