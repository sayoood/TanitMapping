# How the maps are made: modes

TanitMapping turns the cameras of a car into a bird's-eye map of the road around it. Two products come out of the
same network:

- **Semantic map**: every cell of the ground gets a road class: seen-no-class, drivable, lane line, crosswalk,
  arrow/text, non-drivable edge, hatched area, sidewalk/verge. The model works on a 0.2 m grid; maps are
  evaluated on a 0.1 m grid, 100 m ahead of the car and 60 m wide.
- **Colour map**: the true colour of the paved road in every 0.1 m cell, with vehicles and other objects removed
  and gaps filled.

The same weights serve any camera rig: one front camera, three, or all seven cameras of the recording car, with
fisheye (f-theta) or pinhole optics. The geometry of each camera enters as numbers (range, viewing angle, pixels
per metre), never as a camera identity.

| Mode | Input | Memory | Output |
|---|---|---|---|
| Stage 0: map prior | ground-truth maps only (no images) | none | weights that know what roads look like from above |
| Mode 1 | the current frame of every camera | none | map of the current frame |
| Mode 2 | the current frame + odometry | learned BEV memory | map that improves as the car drives |
| Combined map | the current frame + odometry | Mode 2's memory | Mode 2 right in front of the car, mostly Mode 1 farther ahead |
| Mode 3 | Mode-1 maps + odometry | world-frame map (no learning) | a map in world coordinates, built causally |
| Colour map | the current frame + the semantic map | none | road colour per 0.1 m cell |

---

## Stage 0: map prior

A masked BEV autoencoder trained on ground-truth maps alone. It receives a map degraded the way a camera degrades
it (a field-of-view wedge, sparsity that grows with range, shadows behind vehicle-sized blobs, random blocks) and
must reconstruct the full map. It learns road structure: lanes continue, edges come in pairs, crosswalks span
the road. Its weights initialise the BEV network of Mode 1, which then knows how to fill in cells no camera sees.
In the ablations this initialisation is the single largest gain of the semantic map.

## Mode 1: one frame

1. **Image encoder.** A DINOv3 ConvNeXt backbone with a feature pyramid encodes each camera image (stride 4 and
   stride 8), the same weights for every camera.
2. **Geometry-grounded set lifting.** For every BEV cell and a few height hypotheses, each camera that sees the
   point contributes one sample: its image feature plus a geometric descriptor (log range, grazing angle,
   off-axis angle, pixels per metre along x and y, hypothesis elevation, viewing azimuth). The pixels per metre
   come from the Jacobian of the camera projection (Jacobian footprint encoding): they tell the network how
   much detail this camera can deliver for this cell. The samples of a cell form a set fused by attention
   pooling, so any number of cameras works. A cell no camera sees gets a learned "unseen" token. Height
   hypotheses sit at fixed elevation angles, which covers road slope and pitch with the same pixel spacing at
   every range. Features are lifted to a 0.8 m grid (stride 8) and a 0.4 m grid (stride 4).
3. **BEV network.** A U-Net over 0.4 / 0.8 / 1.6 / 3.2 m with transformer blocks at the coarse level decodes
   class logits at 0.4 m and a 0.2 m refinement, plus a coverage head (is this cell observable).

Mode 1 maps only what the cameras see in this frame. Its grid starts at the car and reaches about 100 m ahead;
it has nothing behind the car.

## Mode 2: a learned memory over time

Mode 2 keeps the lifted evidence of past frames in a memory and fuses each new frame into it. Per frame t:

1. **Lift.** Mode 1's encoder and lifter produce the evidence of the current frame on the 0.4 m and 0.8 m grids
   (`B04`, `B08`), plus a near 0.2 m level that is never memorised.
2. **Predict the motion.** Odometry gives the planar motion from the previous rig pose to the current one.
3. **Warp.** The memory of t-1 (`S04`, `S08`, in the rig frame of t-1) is resampled into the rig frame of t
   (bilinear warp of the BEV grid by that motion). Cells that leave the grid are dropped.
4. **Correct the motion.** A pose corrector compares the warped memory with the current evidence on a 1.6 m grid
   (a local correlation volume of plus or minus three cells) and regresses a small planar correction
   (dx, dy, dyaw) with its uncertainty; the memory is warped again with the corrected motion. It is trained
   with the true relative pose under injected odometry noise, and implicitly by the map loss.
   With several cameras, the correction has its own 0.8 m memory that only the main camera feeds (the camera that
   sees the most cells of the grid), and its motion moves the full memory. The corrector learned from forward views
   only: there, the cells beside the car are empty in the current evidence. Side cameras fill them, and the corrector
   would read that as motion. The extra memory costs one lifting and one GRU step at 0.8 m; with one camera nothing
   changes.
5. **Fuse.** A convolutional GRU per grid level merges the warped memory and the current evidence cell by cell.
   It also sees, per cell, the log of an evidence counter and the time step. The counter rides along with the
   memory: each frame it is warped, decays by a factor of 0.97 and grows by one, capped at 50. The GRU's update
   gate decides, per cell and feature channel, how much of the old memory to keep and how much of the new
   evidence to take. A 0.8 m refinement block follows.
6. **Decode.** Mode 1's BEV network decodes the fused memory instead of the single-frame evidence.

**How overlapping areas are aggregated.** A cell seen in many frames is not averaged with fixed weights. Its
memory vector is updated recurrently: the warp brings the previous belief to the cell's new position, and the
learned gate mixes it with the current observation. The gate can trust the old memory where the current view is
far, grazing or occluded and the cell has a long history (a high evidence count). It can trust the new view
where it is close and sharp. The gate starts open (Mode 2 begins at Mode-1 quality) and learns the trade-off
from the map loss. Cells the current frame does not see keep their memory, so the map holds lane lines a
vehicle now covers.

**Behind the car.** The memory grid starts at the car, so whatever the car has passed leaves the grid at step 3.
Mode 2 therefore keeps a trail: every frame its output map is written into a world-frame canvas (Mode 3's
canvas without registration, placed with Mode 2's own corrected poses), and the 30 m behind the car (60 m wide)
is read back from it. With a front camera nothing new is observed behind the car, so a learned memory there would
only carry Mode 2's last estimate, which is exactly what the trail holds. Extending the learned grid itself
behind the car pays off only with rear cameras, which add evidence there. The trail is scored against the clip's
world-frame label map, sampled at the true pose in the current rig frame (`tanitmap/eval/behind.py`).

## Combined map: Mode 2 near the car, Mode 1 farther ahead

Just in front of the car the camera sees the ground badly or not at all, but earlier frames saw it well: a memory
helps. Farther ahead the current frame is the best view there is, and the memory only adds older, coarser views. The
combined map (`tanitmap/models/blend.py`) therefore runs a Mode-1 and a Mode-2 checkpoint on the same frame and mixes
their class probabilities with a weight that depends only on the distance ahead.

- Each model first gets its own temperature, so that the two confidences are comparable.
- The weights, the switch distance and the temperatures are chosen on held-out training clips, never on the
  evaluation clips (`scripts/eval/fit_blend.py`).
- Mode 2's memory and motion correction never see the mix, so they behave exactly as in Mode 2.
- The trail behind the car is fed with the mixed maps, like any other Mode-2 output. The evaluator also scores a trail
  fed by Mode 2 alone (`behind_recurrent`), so that the two can be compared.
- It needs no training, but costs both models per frame.

## Mode 3: world-frame aggregation

Mode 3 builds a map in world coordinates from Mode-1 outputs, without learning:

1. **Canvas.** A rolling world canvas at 0.2 m around the car, re-centred by whole-cell shifts, so no
   resampling error accumulates.
2. **Register.** The odometry pose is refined against the map built so far by a search over lateral offset and
   yaw on 1 m class-probability maps. The shift along the road is not searched: road maps are dominated by
   structure parallel to the motion, so that shift is unobservable and a free search random-walks.
3. **Fuse.** Normalised log-linear pooling (a tempered product of experts) per cell:
   `A_c += w log p_c`, `W += w`, `map = softmax(A / W)`, with `w = reliability(range) x confidence^2`.
   Normalised pooling stays calibrated under the strong correlation of consecutive frames; summing
   log-likelihoods would grow over-confident within a second. Two canvases are fused side by side:
   - a far canvas with reliability `exp(-range / 35 m)`: many views per cell, used for registration and behind
     the car;
   - a near canvas with reliability `exp(-range / 5 m)`: each cell is decided by its nearest views, used ahead
     of the car. Averaging farther, coarser views washed thin lane lines out, and a short range scale on the
     single canvas starved the yaw registration of long-range support.
4. **Read out.** The ego window ahead (x 0 to 100 m) is sampled from the near canvas. Because the canvases keep
   what the car has passed, a window behind the car (x -30 to 0 m) is read from the far canvas: every cell
   there was seen up close already, and averaging more of those views is better there.

Driving forward, the current frame is the nearest view of every cell ahead, so ahead of the car Mode 3 can at best
match Mode 1. Its strength is the area the car has already seen up close: beside and behind it.

## Colour map

- **Targets.** For every training clip, a de-occluded world-frame mosaic of the paved road is built from all
  frames of the clip (`scripts/data/build_colormap.py`). It uses a robust per-cell estimate over all views, a
  per-clip radiometric self-calibration (headlight pattern and exposure removed), only paved-road cells of each
  frame's label, and, in night frames, no light sources or glare (version cm4). When loaded, a target keeps only
  road connected to the car's own road.
- **Model (head 2/3).** Next to the semantic map, a colour head predicts per 0.1 m cell a generated road colour,
  a relight gain for the camera pixel and a copy gate (take the camera pixel or the generated colour). The gate
  is supervised: copy where the relit pixel matches the target, fill in where something covers the road. Head 3
  (colour v4) relights each cell with the gain of the plain road around it, so bright 0.1 m lane lines keep
  their contrast. It copies the camera pixel as road paint where the semantic head predicts paint, the pixel is
  brighter than asphalt and the road around agrees (no vehicle there).
- **Removing vehicles.** Where a vehicle covers the road, the gate must close and the generated colour must
  show the road under it. Up to v3 the generated colour had learned to reproduce what the camera shows, vehicle
  included, because the target and the camera agree almost everywhere. Colour v4 trains with synthetic
  occluders: boxes pasted into the camera images, standing on the road (crops of other scenes, or flat
  car-coloured blocks with a shadow), while the target stays the clean road. The model must then rebuild the
  road under anything that does not belong to it. That did not carry over to real vehicles: the smears stayed.
- **Object masks (colour v5).** The corpus has autolabelled 3D boxes of the vehicles, people and riders in every
  clip. Each box is moved to the camera time (the ego pose is interpolated at the box's own time stamp, the track
  in the world), projected through the clip's front camera, and its outline is removed from what the colour head
  observes. Under a box the camera pixel is never copied; the head must generate the road. Colour v5 is trained
  this way, so it learns to fill box-shaped holes. On a vehicle, a detector supplies such boxes; here they come
  from the corpus and stand for it. The colour evaluation also scores the cells whose camera evidence falls on a
  box.
- **Limits.** A single frame resolves lane markings to a few tens of metres. Farther out, one image row covers
  metres of road and the ground-plane projection error exceeds a cell. The whole-clip target looks sharp there
  only because it uses later, closer frames.

## Cameras

The model is camera-agnostic by construction (set lifting with geometric descriptors). It is trained on the front
camera and on virtual cameras re-rendered from it (pinhole/fisheye, other resolutions, yaw, pitch, height). The
recorded side and rear cameras are a test of agnosticism. The ground-truth labels come from the front camera
over the whole clip. So extra cameras can only show their benefit where the front camera cannot see in the
current frame: the band beside the car and, with the behind-the-car extension, the area behind it.

## How quality is measured

- **Semantic:** IoU per class and mean IoU on the 137 evaluation clips, by range band; calibration (expected
  calibration error); robustness suites (camera geometry, resolution, real multi-camera rigs, odometry noise);
  Mode-3 trajectory error.
- **Thin classes with a tolerance:** lane line, crosswalk, arrow/text, non-drivable edge and hatched area are also
  scored by precision, recall and F1 with a distance tolerance of 0, 0.2 and 0.4 m. IoU counts a 0.15 m line drawn
  one cell beside its true position as a full miss, although the line is usable.
- **Behind the car (Mode 2 and Mode 3):** mean IoU, tolerance F1 and coverage (the share of labelled cells the map
  has) in the 30 m behind the car, against the clip's world-frame label map.
- **Colour:** mean absolute colour error on target cells (all, seen, occluded, unseen, and cells whose camera
  evidence falls on an object box), against the classic "real map" (the current frame projected on the ground),
  and the share of lane-marking contrast a map keeps, by range.
- **Independent check with LiDAR:** the corpus LiDAR ground truth (occupancy of 0.5 m cells, 0.3 to 3 m above the
  road; a reference only, never a model input) checks the labels and the maps on the same cells: how often a road
  label lies on solid structure (guard rail, wall, vegetation), how much of the ground under moving traffic is
  labelled road, and how often a structure bordering the road carries a non-drivable-edge label within 0.5 m.
  It measures label noise, so part of a model's apparent error can be attributed to the labels.
- **Visual:** evidence videos in the studio's Media page.
