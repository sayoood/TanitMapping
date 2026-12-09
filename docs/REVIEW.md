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

## Round 2: independent code review (fresh reader, static) and fixes

An independent reviewer read the geometry, model, data, training, aggregation and evaluation code without access
to round 1's conclusions. No sign or axis error was found in projection, mirroring, warping, pose composition or
raster conventions. The checked-and-correct list covers 30 items, including `project`/`unproject`, `mirror`,
`warp_bev`, the Mode-2 pose target vs. model composition, `FrozenLift`, the aggregator canvas layout and the ATE
integration.

| Severity | Finding | Fix | Verified by |
|---|---|---|---|
| High | Mode 3: the world canvas (204.8 m) re-centred on the rig position, but the window reaches 100 m ahead. The far 40 to 100 m could fall outside the canvas, read back as empty and depress Mode-3 far-range scores | Re-centre on the window centre whenever a window corner comes within 8 m of the canvas edge | Synthetic 220 m curved drive with and without registration: 100 % of window cells carry evidence in every frame |
| Medium | Stage-0 prior selected its checkpoint on the eval split and trained on the Mode-1/2 hold-out clips | `GTFrameDataset(part=...)`: the prior trains on the train half and validates on the hold-out | Code. Current run `prior_v1`: the hold-out score rises monotonically from 2k to 12k steps; the best checkpoint is the final step 12000, so the eval-split selection had no effect |
| Medium | Imagination mask ignored the validity of re-rendered pixels: black regions of virtual cameras counted as seen | `coverage02` samples `pix_valid` at the z=0 anchor | Code |
| Medium | Feature-grid size used ceil(W/8), but the ConvNeXt stem and downsamplers floor; widths not divisible by 8 occurred in the training resize path (up to one stride-8 cell of drift at the right edge) | Geometry uses floor sizes, and training resizes snap the width to the 32-px grid with an identical x/y scale | Property tests unchanged (pass) |
| Medium | Mode 2 trained on 6-frame sequences but is evaluated over whole 200-frame clips | Truncated BPTT: 18-frame sequences in 3 chunks; the memory carries across chunks, gradients are cut | Smoke run |
| Low | Temporal consistency of predictions and its label ceiling used different cell sets | Both use cells labelled in both frames | Code |
| Low | Registration overlap guard looked at a corner candidate | Uses the identity candidate | Code |
| Low | Virtual pitch comment said "down +"; positive pitch looks up | Comment corrected (both signs are evaluated, so results are unaffected) | Code |

## Round 3: audit of the first full results (2026-12-06)

Visual checks of the first colour-target panels and the first complete Mode-1/Mode-3 evaluation.

| Severity | Finding | Fix | Verified by |
|---|---|---|---|
| High | Colour targets: the per-clip ego mask (temporal variance) was empty for a large share of clips (night: reflections move over the hood; standing still: everything is static). The hood was painted into the mosaic once per frame, and density weighting favoured it (nearest views) | Per-rig hood outline from 80 clips (`tanitmap/data/egomask.py`): the one edge that stays sharp in every clip's temporal mean image, found by dynamic programming. A per-clip variance band on top was rejected: asphalt in front of the car is as static as the hood and was masked over. All mosaics rebuilt (version cm2) | Boundary overlays on day/night clips of both rigs; mosaic of the failing night clip has no hood |
| High | Colour targets at night tiled into one headlight-lit patch per frame: each cell takes the brightness of its nearest view | Radiometric self-calibration per clip: log c = albedo + G(image bin) + E(frame). Fitted by plain least squares, then two robust iterations; a robust kernel from the start rejects the illumination difference itself | Night clip: headlight patches gone, residual falls in the plain and again in the robust iterations; day clip: small corrections, verge comb artefacts reduced |
| Medium | Near-field dominance: the nearest views (ego shadow, hood remnants) outweighed all others by density^2 | Density weight capped at its value 6 m ahead | Mosaics of both test clips |
| Medium | Colour model and naive baseline observed hood pixels | The ego mask travels as a 4th image channel through every geometric step of `prepare` and only gates the colour observation; Mode-1/Mode-2 inputs are bit-identical (all paths checked against the previous code) | `test_prep_ego` (no-ego identical on 8 single-camera paths and 3 multicam paths) |
| High | Mode 3 made the trajectory worse than raw odometry (core suite, noisy odometry: both per-frame error and ATE rose several-fold). The SE(2) search chose large shifts along the road in almost every frame, uncorrelated with the needed correction: road maps are dominated by structure parallel to the motion, so that shift is unobservable and became a random walk | Registration searches lateral offset and yaw only (`AggConfig.reg_lon=False`). Lagged registration canvas, Gaussian prior and acceptance margin were added as options and measured, but are off: the lag made things worse (no motion-cancelling bias), and the prior either froze registration (strong) or traded ATE for per-frame error (weak) | Replay of the aggregator on saved Mode-1 predictions of 6 core clips: lateral + yaw has the lowest ATE (below raw odometry) and keeps nearly all of the map-consistency gain of the free search. `reg_lon=True` reproduces the earlier code bit-exactly. Numbers: core-suite tables (generated, not in the repository) |
| Note | Mode 3 stays below Mode 1 even with good registration: driving forward, the current frame is the nearest view of every cell ahead, so causal fusion mostly adds farther views. A shorter range scale gains a little map quality but starves yaw registration of far-range lever arm; it would need a separate registration canvas | Documented in the paper (Sec. Mode 3) | Same replay |

## Round 4: recipe study extensions (2026-12-06)

Review of the code paths added for the recipe study (0.2 m lifting level, ConvNeXt-S, native 1080p band) and of
the pipelines that run it.

| Severity | Finding | Fix | Verified by |
|---|---|---|---|
| High | The colour pipeline and the Mode-1 batch were armed to start training at the same moment (both wait for the latency benchmark). Two trainings need more memory than the host has free next to the other project's services; an OOM could have taken those down | Both pipelines (and `pipeline_v2.sh`) start a training only when no other training runs and enough memory is free (`gate`) | Re-armed pipelines wait correctly |
| Medium | A combination of the costlier recipe changes (input scale, larger encoder, 0.2 m level) could exceed the 100 ms budget, which only the final latency benchmark would have revealed, after a full training | `choose_m1_combo.py` latency guard: interleaved timing of each change against the main recipe scales the measured TensorRT latency; changes with the least gain per cost are dropped until the prediction fits | Timer run on the host; generator of the recipe table exercised on a synthetic decision |
| Medium | With a third lifter the compiled set pooling needs more graph variants (levels x camera counts) than dynamo's default limit; calls past it would have run uncompiled | Limit raised to 32 before compiling | Smoke run of `train_m1.py` with all three changes |
| Medium | Input scales were implicitly relative to the 960-px packs; a native-resolution source would have changed their meaning | `prepare` resamples any source to the 960-px reference (virtual cameras render from the reference density, antialiased); datasets choose the pack, `prepare` only sees the width | Native band vs 960 pack on the same frames: identical crop sizes and pixel-valid fractions, image difference at JPEG noise level, rigs equal up to sub-pixel rounding (real, virtual, mirrored, scaled, stretched band, evaluation rigs) |
| Medium | Mode 2 needs 10 Hz windows, which the native band of training clips (every 4th frame) cannot provide | Mode 2 keeps the 960-px packs with the Mode-1 input scale; a native source is dropped from its recorded preparation, so its evaluation matches its training | Smoke run of `train_m2.py`: recorded preparation without the source |
| Low | `bench_latency.py` always built the default configuration at 960 px | It builds the checkpoint's configuration at its own input size | Smoke run on a ConvNeXt-S / 0.2 m / 1.25x checkpoint |
| Low | Edits written from Windows got CRLF line endings; bash refused the re-armed pipeline scripts | Files normalised to LF before syncing (the repository enforces LF) | Pipelines start; no CR in synced files |
| Note | The 0.2 m level starts as an exact no-op (zero-initialised projection) and later changes only rows below about 40 m; deploy graphs (Mode 1, Mode 2) match the eager model exactly | -- | Unit check on the host |

## Round 5: colour-map evidence videos (2026-12-07)

The first colour-map videos showed implausible maps: smeared vegetation in the targets, and vehicle and tree
smears in the model output.

| Severity | Finding | Fix | Verified by |
|---|---|---|---|
| High | Colour targets took in every labelled cell, including sidewalk/verge and kerbs. Beside rural roads and motorways the verge class is grass and trees, which are not flat: their ground-plane projection is a smear along the viewing rays, and it made up most of the targets | Mosaics (version cm3) gather observations only on paved-road cells (`ROAD_SURFACE`: drivable, lane line, crosswalk, arrow/text, hatched) of each frame's label, dilated by 0.3 m. Training and evaluation weight only these classes | Old/new target panels of the three video clips (day/night, motorway, city, rural) |
| High | Targets tiled into one band per frame (sawtooth wedges off the road): each cell took its colour from its nearest view, which ends abruptly at the hood and the image border | Every view's weight rises over the first 5 m of visible ground and 24 px from the image border; every 10 Hz frame is used; the robust fit anneals the Cauchy scale from 4 sigma, starting from the weighted mean instead of the nearest view | Zoomed target panels: no bands, markings kept. A flatter density weight removed the bands too but blurred the markings and was rejected |
| High | The colour model copied the camera's ground-plane smear of vehicles and roadside objects and never masked non-road. Two causes: cells without a target got no loss, and the targets are radiometrically normalised while the camera pixel is not, so at night the gate learned to distrust the well-lit near road | `ColorHead2`: a learned smooth gain relights the observation before the copy, the copy gate is supervised (copy where the relit pixel matches the target, fill in where it does not), a dilated 0.4 m context branch sees whole vehicle smears, and the output carries the semantic head's paved-road probability; viewers show colour on the predicted road only | Smoke training, evaluation and video render; full run pending |
| High | color_v2 videos: road-only output and vehicles removed, but road paint blurred away beyond the first metres. The copy gate trusted paint less than plain asphalt: paint edges read as target mismatches, so the gate learned to fill paint in with a smoothed colour | Gate match over target shifts of up to one cell; paint cells (lane line, crosswalk, arrow/text) weigh 4x in the colour loss; new metric: paint-to-asphalt luminance contrast kept, by range (`MarkingContrast`) | Diagnosis on 16 evaluation clips (gate and contrast on paint vs asphalt, by range); color_v3 run pending |
| Medium | cm3 targets still held smeared patches on road beyond a barrier or verge (other carriageway, slip roads, parallel streets): labelled road, but seen only through the barrier and its vegetation | Target weight keeps only road cells 4-connected to the road ahead of the car in that frame's label (`ego_road`), applied when targets are loaded (no rebuild) | Panels of the video clips: patches gone, ego road unchanged; weight kept on 120 frames reported in the private notes |
| High | Night targets held tail-light glow (red streaks), clipped highlights and white blow-outs: vehicles alongside keep pace, so their glow sits in the near views that dominate the fit; the dark image periphery is multiplied several-fold by the relighting; other vehicles' lights paint a sawtooth comb on the neighbouring lanes, and the density-weighted inlier share called it consistent | Mosaics version cm4: in night frames, clipped and red-light pixels (with a small halo) are not observations; observations from image regions with a very low fitted illumination gain are dropped; in night clips the confidence also counts every resolving view once (lower of the two inlier shares), except on paint cells, whose retroreflection makes honest views disagree | Trial on five clips (night traffic, night motorway, night city, day): glare and comb gone from the target weight, night paint weight up, day targets bit-identical; numbers in the private notes. Full rebuild into `data/colormap_cm4` |
| High | color_v3 still lost lane markings at 20-40 m although the camera pixel resolves them there: the head's relight gain (predicted from 0.4 m context) learned to darken bright 0.1 m lines | Inference rule (`post_rgb`, `relit_smooth`): relight with the head's gain averaged over the surrounding plain road (P(paint) < 0.1); copy the pixel as paint where the semantic head predicts paint and the pixel is brighter than the generated colour (`paint_copy`). Upper bounds (copy every visible pixel, relit vs raw) located the loss | `eval_color --post`, 137 evaluation clips; colour v4 builds the asphalt-only gain in |
| High | The paint copy overrode the occlusion gate: a bright vehicle over a predicted lane line was copied as a smear | Occluder guard in `paint_copy`: copy only where the non-paint cells around agree with the generated road colour (paint is a thin line in matching asphalt, a vehicle a large mismatching patch) | Occluded-cell error and paint contrast per guard threshold; zoom videos |
| Medium | The colour videos drew 100 m x 60 m at 0.2 m per pixel: 0.15 m lane lines were sub-pixel in every panel, target included | `render_color_video --layout zoom`: real map, model and target, 48 m x 20 m at 0.05 m per pixel | Zoom videos of five evaluation clips |

## Round 6: vehicle removal, behind the car, thin classes (2026-12-09)

User review of the zoom videos: vehicles still appear as smears in the colour map. Requests: a part behind the car
for Mode 2 and Mode 3, and a better validation of the semantic quality.

| Severity | Finding | Fix | Verified by |
|---|---|---|---|
| High | The occluder guard did not remove the smears. Under vehicles the copy gate is mostly closed; the error comes from the generated colour, which had learned to reproduce what the camera shows (target and camera agree almost everywhere), vehicle and roadside tint included | Colour v4 trains with synthetic occluders: boxes standing on the road in the camera images (crops of other scenes, flat car-coloured blocks with a shadow), placed on the lowest observable row of their column, target unchanged (`train_color.py --occluders`) | Error split on occluded cells (copied vs generated) and per-frame panels of the clip in the user's video; augmented batches checked by eye; v4 evaluation pending |
| High | Mode 3 washed out thin lane lines ahead of the car: the 35 m range scale averages each cell over farther, coarser views, and a short scale on the single canvas starved the yaw registration | A second, near canvas with a 5 m range scale is read ahead of the car; registration and the window behind the car keep the 35 m canvas (`AggConfig.out_tau`) | Replay of the aggregator on saved Mode-1 and Mode-2 predictions with noisy odometry (16 evaluation clips): ahead, mean IoU and lane F1 recover to near Mode 1; behind the car, the 35 m canvas scores best; core re-evaluation |
| Medium | Neither Mode 2 nor Mode 3 kept a map behind the car | Mode 3 reads a 30 m window behind the car from its canvas (`readout_xy`). Mode 2 writes its outputs into a trail canvas on its own corrected poses and reads the same window. Both are scored against the clip's world-frame label map at the true pose (`tanitmap/eval/behind.py`), with coverage | Convention of the world map checked against the per-frame labels; one-clip run of the evaluation, then the core re-evaluation |
| Medium | IoU scored a lane line drawn one 0.1 m cell beside its true position as a full miss, so lane quality looked worse than it is and model changes that move lines by a cell were invisible | Thin-class tolerance F1 (lane line, crosswalk, arrow/text, edge, hatched; 0 / 0.2 / 0.4 m) in every evaluation (`ThinF1Accumulator`) | Identical counts to a separate NumPy/OpenCV implementation on saved Mode-2 predictions of two evaluation clips |
| High | Lane lines were under-predicted rather than misplaced (high precision, low recall at a 0.2 m tolerance): a 0.15 m line fills only part of a 0.2 m cell, and cross-entropy and Dice punish a line drawn one cell off as hard as a missing one, so the model hedged towards drivable | Thin-class tolerance soft-F1 loss (`thin_f1_loss`, same definition as the evaluation's tolerance F1) for lane line, crosswalk, arrow/text, edge and hatched; Mode 2 trained on from its last checkpoint with it (m2_v2, `scripts/pipeline_sem.sh`) | Smoke training; m2_v2 core and real-camera evaluations pending |
| Medium | Mode 3 weighs and pools the Mode-1 probabilities, but they are not calibrated, so over-confident frames dominate the fused map | Temperature scaling fitted on held-out train clips (`scripts/eval/fit_temperature.py`, applied in `Mapper.forward` through `MapperConfig.extra["temperature"]`; argmax unchanged) | Calibration on the second half of the held-out clips; core evaluation of Mode 1 + Mode 3 with it pending |

