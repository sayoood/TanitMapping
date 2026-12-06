# Review and optimisation rounds

Each round reviews data handling, camera calibration, the agnostic requirements, model consistency, code
correctness and training quality. Every finding is listed with its fix and how the fix was verified.

## Round 0: architecture bring-up (before the first training run)

| Area | Finding | Fix | Verified by |
|---|---|---|---|
| Training speed | 1 to 2.5 s/step (outliers up to 74 s), 33 to 38 GB. The profile showed broadcast kernels in the lifter, autocast copies, depthwise convs, GroupNorm and NCHW/NHWC conversions; Thor is bandwidth-bound | Dense 3x3 + BN blocks, multi-resolution lifting, compiled set pooling, frozen backbone stages 0-1, compiled BEV network, smaller geometry MLP | `scripts/train/bench_step.py`: 0.43 s/step (1 cam) / 0.66 s (2 cams) at B=8, 7 to 14 GB |
| Calibration | f-theta conventions (forward/backward polynomials, pixel centres, OpenCV camera frame) | Implemented in `geometry/cameras.py` and `project.py` with Newton refinement | GT painted into the camera lines up; virtual-camera round trip < 2e-4 px (`scripts/viz/check_projection.py`, `check_virtual.py`) |
| Display | BEV displayed mirrored (row flip only) | One convention everywhere: raw raster (row 0 = nearest x, col 0 = right), displayed rotated by 180 degrees | Visual check against the camera |
| Real map | World mosaic dominated by the ego hood (comb artefact) | Automatic temporal-variance ego mask | Mosaic check |

## Round 1: correctness, agnosticism and deployability

| Area | Finding | Fix | Verified by |
|---|---|---|---|
| Agnosticism | The lifter's coverage descriptor was normalised by the total number of cameras N, so adding a camera that does not see a cell changed that cell (violates non-interference) | Per-cell view count `log2(1 + |V_g| / K)`, independent of N | `tests/test_agnostic_props.py`: permutation max diff 2.4e-7, non-interference 2.7e-7, 0 cells changed outside the new camera's footprint |
| Agnosticism | Is a 7-camera rig in-distribution for a model trained with 1 to 3 virtual cameras? | Measured the per-cell view counts | 7-camera rig: every seen cell is seen by 1 to 3 cameras (11 / 71 / 18 %), inside the training range |
| Calibration | Surround cameras (used only for evaluation) had never been validated | `scripts/viz/check_multicam.py` paints the GT into all 7 cameras | Lane lines and edges line up in front wide, cross left/right and front tele; frame offsets to the label within 10.6 ms on the checked clip |
| Data | Surround frames can be up to about 60 ms off the label time | The real-camera suite keeps only frames where all 7 cameras are within 20 ms, so 1/3/7-camera variants are scored on identical frames | `MultiCamFrameDataset`, smoke test |
| Deploy | ONNX export failed on the fused attention fast path (`aten::_native_multi_head_attention`) | Fast path disabled during export | TensorRT engine builds |
| Deploy | ONNX constant folding mixed CPU and CUDA tensors | Export from a CPU copy | Engine built; FP16 argmax agreement 99.7 % with PyTorch; 15.8 ms (1 camera, GPU shared with training) |
| Deploy | Is rig compilation exact? | Compared the deploy graph (frozen geometry) with the training graph | max abs logit diff 0.0 (fp32) |
| Training quality | Checkpoints were selected on the eval split (test leakage) | A deterministic ~2 % hold-out of the training clips (`train_val_split`) is used for selection in Mode 1 and Mode 2; eval is for reporting only | Code review |
| Training quality | Weight decay was applied to norms, biases and tokens | Separate no-decay parameter groups (Mode 1, Mode 2) | Code review |
| Code | With `--rig-filter`, the loader was rebuilt every 1000 steps | Compare against the filtered clip list | Code review |
| Eval fairness | Mode 2 and Mode 3 drew different odometry-noise realisations | One noisy trajectory per clip and noise level, shared by both | Code review, smoke test |
| Eval | Mode 2 had no trajectory error (ATE) | Integrate the corrected relative poses and report raw vs. corrected ATE | Smoke test |
| Tooling | Registry listed results whose folders were removed; map-prior checkpoints were offered for inference | Filters in the API | Code review |
