#!/usr/bin/env bash
# Temperature scaling of a Mode-1 checkpoint once a running job has ended, then the core evaluation with it.
# Fits one scalar T on held-out train clips (scripts/eval/fit_temperature.py), writes runs/<RUN>_T/ckpt_best.pt and
# scores it on the core suite: Mode-1 IoU is unchanged (argmax), its calibration changes, and so can Mode 3, which
# weighs and pools the Mode-1 probabilities.  Uses the recipe queue's evaluation gate (MAX_EVAL, EVAL_GB).
#
#   WAIT_PID=<pid> RUN=m1_v2 setsid nohup bash scripts/pipeline_temperature.sh < /dev/null \
#     > ../../logs/temperature.out 2>&1 &
set -u
cd "$(dirname "$0")/.."
PY=../../venv/bin/python
R=../../runs
RUN=${RUN:?set RUN to the Mode-1 run name}
LOG=${LOG:-../../logs/temperature.log}
log() { echo "$(date -Is) $*" | tee -a "$LOG"; }
step() { log "START $*"; if "$@" >> "$LOG" 2>&1; then log "OK    $*"; else log "FAIL  $*"; return 1; fi; }
mem_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
n_evals() {
  ps -eo pid=,ppid=,args= | awk '$3 ~ /python$/ && $4 == "scripts/eval/run_eval.py" {p[$1] = $2}
    END {n = 0; for (i in p) if (!(p[i] in p)) n++; print n}'
}
eval_gate() { while [ "$(n_evals)" -ge "${MAX_EVAL:-2}" ] || [ "$(mem_gb)" -lt "${EVAL_GB:-14}" ]; do sleep 60; done; }

if [ -n "${WAIT_PID:-}" ]; then
  log "temperature: $RUN waits for pid $WAIT_PID"
  while kill -0 "$WAIT_PID" 2> /dev/null; do sleep 120; done
fi
[ -f "$R/$RUN/ckpt_best.pt" ] || { log "FAIL  temperature: no $R/$RUN/ckpt_best.pt"; exit 1; }
eval_gate
step "$PY" scripts/eval/fit_temperature.py --ckpt "runs/$RUN/ckpt_best.pt" --name "$RUN" --write "runs/${RUN}_T" \
  || exit 1
eval_gate
step "$PY" scripts/eval/run_eval.py --suite core --ckpt "runs/${RUN}_T/ckpt_best.pt" --name "${RUN}_T"
log "temperature: $RUN done"
