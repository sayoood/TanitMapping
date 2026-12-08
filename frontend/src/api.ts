import { useCallback, useEffect, useRef, useState } from 'react'

// ----------------------------------------------------------------------------- types
export interface Meta {
  classes: string[]
  colors: number[][]
  unseen: number
  gt_grid: { res: number; x_max: number; y_half: number; rows: number; cols: number; convention: string }
  pred_grid: { res: number; rows: number; cols: number }
  suites: string[]
  label_kinds: string[]
  job_types: Record<string, string>
}
export interface Status {
  time: number
  disk_free_GB: number
  disk_total_GB: number
  mem_GB: Record<string, number>
  gpu: { util: number | null } | null
  gpu_mhz: number | null
  load: string[]
  frames_clips: number
  gt_clips: number
}
export interface ClipRow {
  sha12: string
  clip_id: string
  split: string
  rig: string
  T: number
  has_frames: boolean
  scores: Record<string, number>
}
export interface ClipMeta {
  sha12: string
  clip_id: string
  split: string
  rig: string
  T: number
  has_frames: boolean
  class_share?: number[]
  image?: { width: number; height: number }
  camera?: { cx: number; cy: number; fw: number[]; T: number[][] }
}
export interface CameraModel {
  size: number[]
  pp: number[]
  fw: number[]
  bw: number[]
  max_theta: number
  T_rig_cam: number[][]
}
export interface Poses {
  x: number[]
  y: number[]
  yaw: number[]
  t_us: number[]
  speed: number[]
  z: number[]
}
export interface MosaicGeo {
  x0: number
  y0: number
  res: number
  width: number
  height: number
}
export interface PredSource {
  id: string
  suite: string
  solution: string
  modes: string[]
  ckpt?: string
  clips: string[]
}
export interface FrameIou {
  frames?: number[]
  [mode: string]: (number | null)[] | number[] | undefined
}
export interface RunProgress {
  kind: string
  step: number
  total: number
  status: string
  elapsed_s: number
  eta_s: number
  loss?: number
  best_mIoU?: number
  pid?: number
  updated?: number
}
export interface Run {
  name: string
  progress: RunProgress
  config: any
  checkpoints: string[]
  alive: boolean
}
export interface Job {
  id: string
  type: string
  args: Record<string, any>
  cmd: string[]
  pid: number
  log: string
  started: number
  stopped?: number
  run_dir?: string | null
  alive: boolean
  progress?: RunProgress
  log_tail: string[]
  /** started outside the UI (pipeline script or shell): listed, but not stoppable from here */
  external?: boolean
}
export interface LabelGeom {
  type: 'Polygon' | 'Rect' | 'Point'
  coords: number[][]
}
export interface Label {
  id: number
  sha12: string
  t_start: number
  t_end: number
  kind: string
  severity: number
  view: 'bev' | 'camera'
  geometry: LabelGeom | null
  classes: number[]
  note: string
  source: string
  created: number
}
export interface ModeSummary {
  mIoU: number
  ece: number
  TC: number
  img_mIoU: number
  ms: number
}
export interface RegistryRow {
  time: number
  suite: string
  solution: string
  ckpt: string
  dir: string
  summary: Record<string, Record<string, ModeSummary>>
}
export interface ModeResult {
  frames?: number
  cells?: number
  mIoU: number
  mIoU_all8?: number
  pixel_acc?: number
  iou: Record<string, number>
  precision: Record<string, number>
  recall: Record<string, number>
  f1: Record<string, number>
  gt_share?: Record<string, number>
  by_range: Record<string, { mIoU: number | null; iou: Record<string, number>; cells?: number }>
  ece: number
  nll?: number
  brier?: number
  reliability: { conf: number[]; acc: number[]; count: number[] }
  imagination?: { mIoU: number; cells?: number }
  temporal?: { TC?: number; TC_mIoU?: number; [k: string]: number | undefined }
  ego_motion?: Record<string, number>
  time_per_frame_ms?: number
}
export interface EvalResult {
  suite: string
  solution: string
  ckpt: string
  kind?: string
  modes: string[]
  clips?: number
  wall_s?: number
  variants: Record<string, { modes: Record<string, ModeResult>; gt_temporal?: any; per_clip?: any[] }>
}
export interface InferResult {
  cls_png: string
  conf_png: string
  cams: { raw: string; overlay: string }[]
  ms: number
  iou: Record<string, number>
  mIoU: number | null
  n_cams: number
  image_hw: number[]
  rig: any
  kind?: string
}
export interface MediaItem {
  path: string
  bytes: number
  mtime: number
  category: string
  title: string
  desc: string
  clip: string
  run: string
  rule: string
  layout: string
  tags: string[]
}
export interface MediaCategory {
  id: string
  title: string
  desc: string
}
export interface MediaCatalog {
  categories: MediaCategory[]
  items: MediaItem[]
  clips?: Record<string, string> // scene label per clip id
  runs?: Record<string, string> // short description per run
}
export interface DocInfo {
  id: string
  title: string
  desc: string
}

// ----------------------------------------------------------------------------- fetch helpers
export class ApiError extends Error {
  status: number
  constructor(status: number, msg: string) {
    super(msg)
    this.status = status
  }
}

async function parse(res: Response): Promise<any> {
  const txt = await res.text()
  if (!res.ok) {
    let detail = txt
    try {
      const j = JSON.parse(txt)
      detail = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail ?? j)
    } catch {
      /* keep text */
    }
    throw new ApiError(res.status, detail.slice(0, 600) || res.statusText)
  }
  try {
    return JSON.parse(txt)
  } catch {
    // server-side NaN literals
    return JSON.parse(txt.replace(/\bNaN\b/g, 'null').replace(/-?Infinity\b/g, 'null'))
  }
}

export async function jget<T>(url: string, signal?: AbortSignal): Promise<T> {
  return parse(await fetch(url, { signal }))
}
export async function jsend<T>(method: 'POST' | 'PUT' | 'DELETE', url: string, body?: unknown): Promise<T> {
  return parse(
    await fetch(url, {
      method,
      headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    }),
  )
}

export interface ApiState<T> {
  data: T | undefined
  error: string | null
  loading: boolean
  reload: () => void
}

/** Fetch JSON with optional polling; url=null disables. Keeps the previous data while reloading. */
export function useApi<T>(url: string | null, opts: { poll?: number } = {}): ApiState<T> {
  const [data, setData] = useState<T | undefined>(undefined)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState<boolean>(!!url)
  const [tick, setTick] = useState(0)
  const urlRef = useRef(url)
  urlRef.current = url
  useEffect(() => {
    if (!url) {
      setData(undefined)
      setError(null)
      setLoading(false)
      return
    }
    let dead = false
    const ctl = new AbortController()
    setLoading(true)
    const run = () =>
      jget<T>(url, ctl.signal)
        .then((d) => {
          if (!dead) {
            setData(d)
            setError(null)
          }
        })
        .catch((e) => {
          if (!dead && e.name !== 'AbortError') setError(String(e.message ?? e))
        })
        .finally(() => {
          if (!dead) setLoading(false)
        })
    run()
    const iv = opts.poll ? window.setInterval(run, opts.poll) : 0
    return () => {
      dead = true
      ctl.abort()
      if (iv) window.clearInterval(iv)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [url, opts.poll, tick])
  const reload = useCallback(() => setTick((x) => x + 1), [])
  return { data, error, loading, reload }
}

export const enc = encodeURIComponent
export const frameUrl = (sha: string, t: number, what: 'image.jpg' | 'gt.png' | 'ortho.png') =>
  `/api/clip/${sha}/frame/${t}/${what}`
export const predUrl = (sha: string, t: number, src: string, mode: string, what: 'cls' | 'conf') =>
  `/api/clip/${sha}/frame/${t}/pred.png?src=${enc(src)}&mode=${mode}&what=${what}`
