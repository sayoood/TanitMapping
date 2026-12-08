#!/usr/bin/env bash
# Road-surface colour map (Stage 1c) on the compute host.
# Waits until the main pipeline has measured latency (so that benchmark runs on a quiet GPU) and until the colour
# targets are built, then trains the colour head on top of the Mode-1 checkpoint, evaluates it and renders the
# colour-map videos.
#
#   setsid nohup bash scripts/pipeline_color.sh < /dev/null > ../../logs/color.out 2>&1 &
set -u
cd "$(dirname "$0")/.."
PY=../../venv/bin/python
LOG=../../logs/color.log
RUN=${RUN:-color_v3}          # v2: head 2 (relit copy, supervised gate, road mask) on cm3 targets
                              # v3: + ego-connected road targets, paint weight, shift-tolerant gate
REEVAL=${REEVAL:-}            # optional earlier run to re-score with the current targets and metrics
POLL=${POLL:-120}             # gate poll (s); short to take the slot right after the running training
log() { echo "$(date -Is) $*" | tee -a "$LOG"; }
step() { log "START $*"; if "$@" >> "$LOG" 2>&1; then log "OK    $*"; else log "FAIL  $*"; fi; }
mem_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
# one GPU training at a time (the GPU is time-shared), and only with headroom (the Mode-1 batch trains in the same
# window): an OOM on this host could kill a running job or a co-hosted service
gate() {
  while pgrep -f "python scripts/train/train_" > /dev/null || [ "$(mem_gb)" -lt "${MIN_GB:-18}" ]; do sleep "$POLL"; done
}

log "color: waiting for the latency benchmark of the main pipeline and for the colour targets"
while ! grep -q "\(OK\|FAIL\) .*bench_latency" ../../logs/pipeline.log 2>/dev/null; do sleep 300; done
while pgrep -f "^../../venv/bin/python scripts/data/build_colormap.py" > /dev/null; do sleep 300; done

if [ -n "$REEVAL" ]; then
  step "$PY" scripts/eval/eval_color.py --ckpt "runs/$REEVAL/ckpt_best.pt" --name "${REEVAL}_re" --variants nominal
fi
gate
step "$PY" scripts/train/train_color.py --run "$RUN" --init runs/m1_v1/ckpt_best.pt --steps 12000
step "$PY" scripts/eval/eval_color.py --ckpt "runs/$RUN/ckpt_best.pt" --name "$RUN"
# colour-map videos of the clips the main pipeline renders (first, middle and last clip of the core suite)
CLIPS=$(ls ../../runs/eval/core/m1_v1/preds 2>/dev/null | sed 's/\.npz$//' | awk 'NR==1{a=$0} {b[NR]=$0} END{print a, b[int(NR/2)+1], b[NR]}')
for c in $CLIPS; do step "$PY" scripts/viz/render_color_video.py --clip "$c" --ckpt "runs/$RUN/ckpt_best.pt"; done
step bash paper/build.sh
log "color: done"
