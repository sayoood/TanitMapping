# TanitMapping

Rig-agnostic, real-time, camera-only mapping of road infrastructure: drivable area, lane lines, crosswalks,
arrows/text, road edges, hatched areas and sidewalks, as a dense bird's-eye-view (BEV) map.

* **Mode 1**: one frame from any number of cameras of any type → map (`tanitmap/models/mapper.py`).
* **Mode 2**: learned recurrent Bayes filter. The memory is warped by ego motion, the ego motion is corrected by
  feature correlation, and ConvGRUs update the memory (`tanitmap/models/temporal.py`).
* **Mode 3**: algorithmic world-frame aggregation of Mode-1 maps, with SE(2) registration and log-linear pooling
  (`tanitmap/mapping/aggregator.py`).
* **TanitBench**: one reusable evaluation runner for every solution and checkpoint. It covers quality by class and
  range, calibration, temporal consistency, imagination, ego-motion consistency, compute and camera agnosticism
  (`tanitmap/eval/`).
* **Mapping tool**: web front end for replay, real-map views, comparison, evaluation, labelling, pipelines and an
  agnostic lab (`frontend/`, served by `tanitmap/server/app.py`).
* **Paper**: `paper/main.tex` (method, theory, benchmark). Results come from a generated file that is not in this
  repository.

## Why it is camera-agnostic

Geometry-Grounded Set Lifting (`tanitmap/models/lifter.py`) queries every BEV cell in every camera through that
camera's own projection function (f-theta, pinhole, equidistant; any central camera). Each sample carries a
camera-independent geometric descriptor, which includes a Jacobian Footprint Encoding of the local resolution.
The samples of a cell are fused by masked attention pooling over the set of (camera, elevation hypothesis) pairs.
The operator is therefore permutation invariant and non-interfering: a camera that does not see a cell cannot
change it. `tests/test_agnostic_props.py` checks these properties numerically, and the agnosticism suite
(`tanitmap/eval/suites.py`: 16 virtual rig variants plus real 1/3/7-camera rigs) measures robustness.

## Layout

```
tanitmap/            library: data, geometry, models, mapping (Mode 3), training, eval, deploy (TensorRT), server
scripts/data/        dataset packing (frames, labels, surround cameras)
scripts/train/       train_prior.py (Stage 0), train_m1.py (Stage 1), train_m2.py (Stage 2), profilers
scripts/eval/        run_eval.py (suites), fit_blend.py (combined map: Mode 2 near, Mode 1 far), bench_latency.py (eager / TensorRT, 1/3/7 cameras)
scripts/viz/         calibration checks, overlay videos (map classes, road colour), explainer motion graphics
scripts/paper/       make_results.py: results tables for the paper (generated, git-ignored)
tests/               structural property tests
frontend/            React + TypeScript mapping tool
paper/               LaTeX sources (build with paper/build.sh on the compute host)
docs/REVIEW.md       review and optimisation rounds: findings and fixes
```

## Training recipe (single Jetson Thor)

```bash
python scripts/train/train_prior.py --run prior_v1 --steps 12000 --bs 24          # Stage 0: label-only map prior
python scripts/train/train_m1.py --run m1_v1 --init-bev runs/prior_v1/ckpt_best.pt  # Stage 1: Mode 1
python scripts/train/train_m2.py --run m2_v1 --init runs/m1_v1/ckpt_best.pt        # Stage 2: Mode 2
python scripts/eval/run_eval.py --suite core --ckpt runs/m2_v1/ckpt_best.pt
python scripts/eval/run_eval.py --suite agnostic --ckpt runs/m1_v1/ckpt_best.pt
python scripts/eval/bench_latency.py --ckpt runs/m1_v1/ckpt_best.pt
```

The whole chain runs unattended.
The GPU is time-shared, so trainings take turns: one at a time, and only with free memory.
Evaluations are partly CPU-bound, so they run next to the trainings.
`bench_latency.py` pauses the other GPU jobs while it measures (SIGSTOP / SIGCONT; `--no-pause` measures under load).
- `scripts/pipeline_after_m1.sh`: Mode 2, all evaluations, latency, paper, videos.
- Side by side with it, once the Mode-2 training is done:
  - `scripts/pipeline_color.sh`: the road-surface colour map. Targets come from `scripts/data/build_colormap.py`, training from `scripts/train/train_color.py`, evaluation from `scripts/eval/eval_color.py`.
  - `scripts/pipeline_m1batch.sh`: Mode-1 recipe experiments, each scored on the held-out train clips:
    - ground band stretched to full rows, `--band stretch`
    - wider scale range
    - heavier rare classes with per-frame Dice
    - unfrozen backbone stages
    - 1.25x input, `--in-scale`
    - a 0.2 m lifting level for x < 40 m, `--near02 40`
    - the DINOv3 ConvNeXt-S encoder, `--backbone dinov3_convnext_small`
    - 1.25x input from the native 1080p ground band, `--source b1080` (packs from `scripts/data/fetch_frames.py --res 1080`)

    After probes of input scale and post-hoc logit biases, it runs a full run (`m1_v2`) combining the winners.
    `scripts/eval/choose_m1_combo.py` picks them, and its latency guard keeps the combination within 100 ms.
- Then `scripts/pipeline_v2.sh`: Mode 2 retrained on `m1_v2` (`m2_v2`) next to the full evaluation of `m1_v2`, then the latency of `m2_v2`, its evaluations, paper.
- Then, once `m2_v2` is trained, `scripts/pipeline_ablations.sh`: no map prior; rig-A-only training.
- Then, once those are trained, `scripts/pipeline_ablations2.sh`: no Jacobian Footprint Encoding, `--no-jfe`; metric height hypotheses, `--anchors metric`.
- `scripts/pipeline_tele.sh`: Mode 1 with the front wide and the front tele camera. The tele packs come from `scripts/data/fetch_upstream_cams.py --pack t1280`; training (`--second <camera>.<pack>`) adds the recorded tele view to most batches and leaves it out of the rest, so the model also runs on the wide camera alone. The evaluation scores both.

Experiments and ablations stop at a common step of the main run's schedule and are compared with its snapshot there.
Ablations change the first recipe (`m1_v1`), so each isolates one component.

## Data and licence

The models are trained on clips of NVIDIA's PhysicalAI-Autonomous-Vehicles dataset with automatically generated
(SAM 3-based) BEV labels. That data is licensed for internal development and must not be redistributed.
This repository therefore contains **code only**: no frames, labels, renders, videos, checkpoints or result
numbers. Everything derived from the data stays on the compute host (`data/`, `runs/`, `media/`, `cache/` and
`paper/generated/` are git-ignored).
