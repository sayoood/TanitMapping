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
                              # v4: RUN=color_v4 INIT=runs/color_v3/ckpt_best.pt TRAIN_ARGS="--head 3 --gate-shift-far 2"
                              #     SWAP_DIR=../../data/colormap_cm4 (cm4 targets, built next to the current ones)
INIT=${INIT:-runs/m1_v1/ckpt_best.pt}
TRAIN_ARGS=${TRAIN_ARGS:-}
SWAP_DIR=${SWAP_DIR:-}        # a finished target set to swap in for data/colormap (old one kept as data/colormap_old_<v>)
ZOOM=${ZOOM:-}                # extra clips for zoom-layout videos (0.05 m per pixel)
EVAL_ARGS=${EVAL_ARGS:-}      # extra eval_color.py arguments (v5: --objmask mask)
RENDER_ARGS=${RENDER_ARGS:-}  # extra render_color_video.py arguments (v5: --objmask)
NOWAIT=${NOWAIT:-}            # 1: skip the waits for the main pipeline's benchmark and the target builders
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

if [ -z "$NOWAIT" ]; then
  log "color: waiting for the latency benchmark of the main pipeline and for the colour targets"
  while ! grep -q "\(OK\|FAIL\) .*bench_latency" ../../logs/pipeline.log 2>/dev/null; do sleep 300; done
  while pgrep -f "^../../venv/bin/python scripts/data/build_colormap.py" > /dev/null; do sleep 300; done
fi
if [ -n "$SWAP_DIR" ]; then
  # every builder shard must have finished ("done" line) before the target set is swapped in
  for f in ../../logs/colormap_cm4_0.log ../../logs/colormap_cm4_1.log; do
    grep -q '"done"' "$f" || { log "color: $f has no done line, not swapping"; exit 1; }
  done
  log "color: target build errors: $(cat ../../logs/colormap_cm4_*.log | grep -c '"error"')"
  OLD=$(python3 -c "import json;print(json.load(open('../../data/colormap/001e7d520dd0.json')).get('version','old'))" 2>/dev/null || echo old)
  mv ../../data/colormap "../../data/colormap_old_$OLD" && mv "$SWAP_DIR" ../../data/colormap     && log "color: swapped $SWAP_DIR in for data/colormap (previous kept as data/colormap_old_$OLD)"     || { log "color: swap failed"; exit 1; }
fi

if [ -n "$REEVAL" ]; then
  step "$PY" scripts/eval/eval_color.py --ckpt "runs/$REEVAL/ckpt_best.pt" --name "${REEVAL}_re" --variants nominal
fi
gate
# shellcheck disable=SC2086
step "$PY" scripts/train/train_color.py --run "$RUN" --init "$INIT" --steps 12000 $TRAIN_ARGS
# shellcheck disable=SC2086
step "$PY" scripts/eval/eval_color.py --ckpt "runs/$RUN/ckpt_best.pt" --name "$RUN" $EVAL_ARGS
# colour-map videos of the clips the main pipeline renders (first, middle and last clip of the core suite)
CLIPS=$(ls ../../runs/eval/core/m1_v1/preds 2>/dev/null | sed 's/\.npz$//' | awk 'NR==1{a=$0} {b[NR]=$0} END{print a, b[int(NR/2)+1], b[NR]}')
# shellcheck disable=SC2086
for c in $CLIPS; do step "$PY" scripts/viz/render_color_video.py --clip "$c" --ckpt "runs/$RUN/ckpt_best.pt" $RENDER_ARGS; done
# shellcheck disable=SC2086
for c in $CLIPS $ZOOM; do step "$PY" scripts/viz/render_color_video.py --clip "$c" --ckpt "runs/$RUN/ckpt_best.pt" --layout zoom $RENDER_ARGS; done
step bash paper/build.sh
log "color: done"
