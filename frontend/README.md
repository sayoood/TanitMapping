# TanitMapping Mapping Tool (front end)

Single-page dark-theme research UI for the camera-based BEV road-mapping system.
React 18 + TypeScript + Vite; only `react`, `react-dom`, `react-router-dom` as runtime dependencies.
All rasters and charts are hand-written Canvas2D / SVG (no UI kit, no charting library).

## Build and serve

The deliverable is the production build, served by the FastAPI server (`tanitmap/server/app.py`) at `/`
(it mounts `frontend/dist` **at server start**, so restart the server after the very first build).

```bash
# local dev box (Git Bash): mirror the repo to thor3
bash sync.sh
# build on thor3 (Node 22 is not on PATH by default); never run npm on the dev box
ssh tsf-thor 'cd ~/sam3_map_gt/workspace/TanitMapping/frontend && export PATH=$HOME/sam3_map_gt/tools/node/bin:$PATH && npm install && npm run build'
scp tsf-thor:sam3_map_gt/workspace/TanitMapping/frontend/package-lock.json frontend/package-lock.json
# first build only:
ssh tsf-thor 'cd ~/sam3_map_gt/workspace/TanitMapping && bash scripts/server_restart.sh'
```

Later builds only replace files in `dist/`; the running server picks them up without a restart (hard-reload the tab).
The app uses hash routing (`/#/replay/<sha12>?t=60`) so deep links work with the plain static mount.
`npm run dev` starts Vite on :5173 and proxies `/api` and `/media` to `http://127.0.0.1:8790`.
`npm run build` runs `tsc --noEmit` first (strict mode) and must finish without errors.

## Pages (left navigation)

| Route | Page |
|---|---|
| `/` | Dashboard: disk / memory / GPU / load, frames-ready progress, active jobs, training runs with loss sparklines and latest val mIoU, eval leaderboard (polls every 5 s) |
| `/explorer` | Sortable / filterable clip table (state in the URL); click a row to open Replay |
| `/replay/:sha` | Centrepiece: camera view (+ optional BEV-layer overlay projected into the image), grid of synchronised BEV panels (GT, prediction, error TP/FP/FN, disagreement, confidence, real-map ortho, ortho + semantics), timeline with per-frame mIoU chart, mini world map, legend, labeling mode |
| `/world/:sha` | Zoomable real-map mosaic, trajectory, current ego window, distance measure tool, labels, experimental GT world map |
| `/compare` | Two sources/modes side by side + difference map, per-class deltas (this frame / whole eval), Mode 1 vs 2 vs 3 scorecard (table, bars, radar) |
| `/evaluation` | Registry leaderboard, result drill-down (per-class IoU, P/R/F1, by-range, reliability, temporal / imagination / ego-motion, agnosticism retention chart, per-clip), latency table, launch-eval dialog |
| `/labels` | Label list with filters, edit, delete, JSON export, jump to label in Replay |
| `/pipelines` | One form per job type (checkpoint pickers), live job list with progress / ETA / log tail / stop, run curves |
| `/lab` | Agnostic Lab: virtual rig form + presets, `/api/infer`, camera images, predicted BEV vs GT, history table |
| `/media` | Gallery of `/api/media` (licence-restricted data stays on the server) |

URL state: Replay keeps `t`, `src`, `src2`, `p` (panel list, e.g. `gt,pred:m1,err:m1,dis:m2:m3,ortho,blend:gt`), `cam`
(`none|gt|pred:m1`) and `label=1`. Compare keeps `sha,t,a,am,b,bm`; Evaluation keeps `suite,solution,f`.

## Keyboard (Replay; `?` shows the list)

Space play/pause, Left/Right frame step (Shift = 10), Home/End, `[` `]` speed, `0` reset zoom, `L` labeling mode,
`I`/`O` label in/out marks, wheel = zoom, drag = pan (synchronised across all BEV panels), double-click = reset.
In labeling mode: click points, double-click or Enter closes a polygon, Backspace undoes, Esc cancels, right/middle mouse pans.
World map: Space, arrows, `M` measure, Esc clears, `0` fit.

## Conventions

* Colours come only from `/api/meta` (`classes`, `colors`); 255 = unseen is transparent (optional dark-red display).
  Per-class visibility and opacity are global and persisted in localStorage.
* Ego-frame rasters (GT 1000x600 @ 0.1 m, predictions 500x300 @ 0.2 m, ortho) are in the raw GT convention
  (row 0 = x 0 m, col 0 = y -30 m). They are displayed rotated by 180 deg (driver view: forward up, left on the left) -
  for a row-major array that is just reversed index order (`lib/raster.ts`). Display-space metres are `u = 30 - y`, `v = 100 - x`.
* Single-channel PNGs are decoded through an offscreen canvas (R channel) into `Uint8Array`s, kept in LRU caches
  (`lib/raster.ts`); playback prefetches ahead and only advances when the next frame is decoded for every panel.
* World mosaic georef: pixel (r, c) -> `x = x0 + (c+.5)res`, `y = y0 + (height-r-.5)res`; poses give `x, y, yaw` per frame.
  Ego-frame -> world: `X = px + x cos(yaw) - y sin(yaw)`, `Y = py + x sin(yaw) + y cos(yaw)`.
* Label geometry: `{type: Polygon|Rect|Point, coords}`; BEV labels in rig metres `[x, y]`, camera labels in 960x540 image pixels.
* The GT world map (`worldmap_gt.*`) is rendered under the hypothesis rows = x, cols = y (north-up); it is flagged
  experimental and has transpose / flip toggles to verify the axes.

## Server additions

One read-only endpoint was added to `tanitmap/server/app.py`: `GET /api/clip/{sha12}/camera` (front-camera f-theta model at the
served frame resolution: size, principal point, forward/backward polynomials, `max_theta`, `T_rig_cam`). The Replay camera overlay uses it
to project the BEV layer onto the image (ground-plane ray casting in `lib/camera.ts`).

## Layout of `src/`

`api.ts` (types, fetch, `useApi` polling hook) - `state.tsx` (meta, class style, toasts) - `ui.tsx` (cards, progress, modal, hotkeys) -
`charts.tsx` (SVG line / bar / column / radar / reliability) - `lib/` (raster decode + colouring, shared viewport, panel pipeline, camera projection,
drawing tools, world helpers) - `components/` (BevPanel, CameraView, Timeline, MiniMap, Legend, PanelCell, label form, ...) - `pages/`.
