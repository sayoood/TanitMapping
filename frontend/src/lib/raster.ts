// Raster decoding, caching and colouring.
// Raw ego-frame rasters: row 0 = x 0 m (nearest), col 0 = y -30 m (vehicle RIGHT). Display (driver view) = rotate 180 deg,
// which for a row-major array is simply the reversed index order.

export interface Codes {
  w: number
  h: number
  data: Uint8Array
}

export class LRU<K, V> {
  private m = new Map<K, V>()
  constructor(private cap: number) {}
  get(k: K): V | undefined {
    const v = this.m.get(k)
    if (v !== undefined) {
      this.m.delete(k)
      this.m.set(k, v)
    }
    return v
  }
  has(k: K) {
    return this.m.has(k)
  }
  set(k: K, v: V) {
    this.m.delete(k)
    this.m.set(k, v)
    while (this.m.size > this.cap) {
      const first = this.m.keys().next().value as K
      this.m.delete(first)
    }
  }
}

const inflight = new Map<string, Promise<any>>()
function dedupe<T>(key: string, cache: LRU<string, T>, make: () => Promise<T>): Promise<T> {
  const hit = cache.get(key)
  if (hit !== undefined) return Promise.resolve(hit)
  const p = inflight.get(key)
  if (p) return p
  const q = make()
    .then((v) => {
      cache.set(key, v)
      return v
    })
    .finally(() => inflight.delete(key))
  inflight.set(key, q)
  return q
}

async function fetchBitmap(url: string, premultiply: 'none' | 'premultiply' = 'none'): Promise<ImageBitmap> {
  const res = await fetch(url)
  if (!res.ok) {
    let msg = res.statusText
    try {
      const j = await res.json()
      msg = typeof j.detail === 'string' ? j.detail : msg
    } catch {
      /* ignore */
    }
    throw new Error(`${res.status} ${msg}`)
  }
  const blob = await res.blob()
  return createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: premultiply })
}

let scratch: HTMLCanvasElement | null = null
function scratchCtx(w: number, h: number) {
  if (!scratch) scratch = document.createElement('canvas')
  scratch.width = w
  scratch.height = h
  return scratch.getContext('2d', { willReadFrequently: true })!
}

export function bitmapToCodes(bmp: ImageBitmap): Codes {
  const ctx = scratchCtx(bmp.width, bmp.height)
  ctx.drawImage(bmp, 0, 0)
  const px = ctx.getImageData(0, 0, bmp.width, bmp.height).data
  const n = bmp.width * bmp.height
  const data = new Uint8Array(n)
  for (let i = 0, j = 0; i < n; i++, j += 4) data[i] = px[j]
  return { w: bmp.width, h: bmp.height, data }
}

const codesCache = new LRU<string, Codes>(200)
/** Single-channel PNG (class codes or confidence) -> Uint8Array in raw convention. */
export function loadCodes(url: string): Promise<Codes> {
  return dedupe(url, codesCache, async () => {
    const bmp = await fetchBitmap(url)
    const c = bitmapToCodes(bmp)
    bmp.close()
    return c
  })
}
export function peekCodes(url: string): Codes | undefined {
  return codesCache.get(url)
}

export interface Img {
  canvas: HTMLCanvasElement
  w: number
  h: number
}
const orthoCache = new LRU<string, Img>(40)
/** RGBA PNG (ortho) -> canvas in DISPLAY orientation (rotated 180 deg). */
export function loadOrtho(url: string): Promise<Img> {
  return dedupe(url, orthoCache, async () => {
    const bmp = await fetchBitmap(url, 'none')
    const c = document.createElement('canvas')
    c.width = bmp.width
    c.height = bmp.height
    const ctx = c.getContext('2d')!
    ctx.translate(bmp.width, bmp.height)
    ctx.scale(-1, -1)
    ctx.drawImage(bmp, 0, 0)
    const out = { canvas: c, w: bmp.width, h: bmp.height }
    bmp.close()
    return out
  })
}

export const peekOrtho = (url: string) => orthoCache.get(url)
const imgCache = new LRU<string, HTMLImageElement>(80)
export const peekImage = (url: string) => imgCache.get(url)
export function loadImage(url: string): Promise<HTMLImageElement> {
  return dedupe(url, imgCache, () => {
    return new Promise<HTMLImageElement>((res, rej) => {
      const im = new Image()
      im.onload = () => res(im)
      im.onerror = () => rej(new Error('image failed to load'))
      im.src = url
    })
  })
}

export async function dataUrlToCodes(dataUrl: string): Promise<Codes> {
  const bmp = await fetchBitmap(dataUrl)
  const c = bitmapToCodes(bmp)
  bmp.close()
  return c
}

// ----------------------------------------------------------------------------- palette
export type RGB = [number, number, number]
export interface ClassStyle {
  palette: RGB[]
  vis: boolean[] // per class 0..7
  opacity: number // 0..1
  showUnseen: boolean
}
export const UNSEEN = 255

export function makeCanvas(w: number, h: number, into?: HTMLCanvasElement): HTMLCanvasElement {
  const c = into ?? document.createElement('canvas')
  if (c.width !== w) c.width = w
  if (c.height !== h) c.height = h
  return c
}

/** Class codes -> RGBA canvas in display orientation. */
export function colorizeCodes(c: Codes, st: ClassStyle, into?: HTMLCanvasElement): HTMLCanvasElement {
  const { w, h, data } = c
  const cv = makeCanvas(w, h, into)
  const ctx = cv.getContext('2d')!
  const img = ctx.createImageData(w, h)
  const buf = new Uint32Array(img.data.buffer)
  const lut = new Uint32Array(256)
  const a = Math.round(st.opacity * 255)
  for (let k = 0; k < 256; k++) {
    if (k < st.palette.length && st.vis[k]) {
      const [r, g, b] = st.palette[k]
      lut[k] = (a << 24) | (b << 16) | (g << 8) | r
    } else if (k === UNSEEN && st.showUnseen) lut[k] = (150 << 24) | (34 << 16) | (28 << 8) | 28
    else lut[k] = 0
  }
  const n = w * h
  for (let i = 0; i < n; i++) buf[n - 1 - i] = lut[data[i]]
  ctx.putImageData(img, 0, 0)
  return cv
}

const rgbaU32 = (r: number, g: number, b: number, a: number) => ((a << 24) | (b << 16) | (g << 8) | r) >>> 0

export const ERR_COLORS = {
  tp: [56, 200, 110] as RGB,
  fp: [255, 150, 40] as RGB,
  fn: [70, 140, 255] as RGB,
  both: [235, 50, 60] as RGB,
}

/** TP / FP / FN map of a prediction vs GT (GT 1000x600 raw, pred 500x300 raw upsampled by index). Only visible classes count. */
export function errorMap(gt: Codes, pred: Codes, st: ClassStyle, into?: HTMLCanvasElement): HTMLCanvasElement {
  const { w, h } = gt
  const cv = makeCanvas(w, h, into)
  const ctx = cv.getContext('2d')!
  const img = ctx.createImageData(w, h)
  const buf = new Uint32Array(img.data.buffer)
  const sx = pred.w / w
  const sy = pred.h / h
  const a = Math.round(Math.max(0.35, st.opacity) * 255)
  const tp = rgbaU32(...ERR_COLORS.tp, Math.round(a * 0.55))
  const fp = rgbaU32(...ERR_COLORS.fp, a)
  const fn = rgbaU32(...ERR_COLORS.fn, a)
  const both = rgbaU32(...ERR_COLORS.both, a)
  const n = w * h
  for (let r = 0; r < h; r++) {
    const pr = Math.min(pred.h - 1, Math.floor(r * sy)) * pred.w
    for (let c = 0; c < w; c++) {
      const g = gt.data[r * w + c]
      if (g === UNSEEN) continue
      const p = pred.data[pr + Math.min(pred.w - 1, Math.floor(c * sx))]
      const gv = g < 8 && st.vis[g]
      const pv = p < 8 && st.vis[p]
      let v = 0
      if (g === p) v = gv ? tp : 0
      else if (gv && pv) v = both
      else if (gv) v = fn
      else if (pv) v = fp
      buf[n - 1 - (r * w + c)] = v
    }
  }
  ctx.putImageData(img, 0, 0)
  return cv
}

/** Where two predictions disagree. Agreeing cells are drawn dim in the class colour. */
export function disagreeMap(a: Codes, b: Codes, st: ClassStyle, into?: HTMLCanvasElement): HTMLCanvasElement {
  const { w, h } = a
  const cv = makeCanvas(w, h, into)
  const ctx = cv.getContext('2d')!
  const img = ctx.createImageData(w, h)
  const buf = new Uint32Array(img.data.buffer)
  const sx = b.w / w
  const sy = b.h / h
  const hot = rgbaU32(255, 60, 90, 235)
  const dimA = (k: number) => {
    const [r, g, bb] = st.palette[k] ?? [60, 60, 60]
    return rgbaU32(r, g, bb, 55)
  }
  const dim = Array.from({ length: 8 }, (_, k) => dimA(k))
  const n = w * h
  for (let r = 0; r < h; r++) {
    const br = Math.min(b.h - 1, Math.floor(r * sy)) * b.w
    for (let c = 0; c < w; c++) {
      const pa = a.data[r * w + c]
      const pb = b.data[br + Math.min(b.w - 1, Math.floor(c * sx))]
      let v = 0
      if (pa === UNSEEN && pb === UNSEEN) v = 0
      else if (pa !== pb) v = (pa < 8 && st.vis[pa]) || (pb < 8 && st.vis[pb]) ? hot : 0
      else v = pa < 8 && st.vis[pa] ? dim[pa] : 0
      buf[n - 1 - (r * w + c)] = v
    }
  }
  ctx.putImageData(img, 0, 0)
  return cv
}

// inferno-like colour map
const STOPS: [number, RGB][] = [
  [0, [0, 0, 4]],
  [0.2, [66, 10, 104]],
  [0.4, [147, 38, 103]],
  [0.6, [221, 81, 58]],
  [0.8, [252, 165, 10]],
  [1, [252, 255, 164]],
]
export function heat(v: number): RGB {
  const x = Math.max(0, Math.min(1, v))
  for (let i = 1; i < STOPS.length; i++) {
    if (x <= STOPS[i][0]) {
      const [x0, c0] = STOPS[i - 1]
      const [x1, c1] = STOPS[i]
      const f = (x - x0) / (x1 - x0)
      return [c0[0] + (c1[0] - c0[0]) * f, c0[1] + (c1[1] - c0[1]) * f, c0[2] + (c1[2] - c0[2]) * f].map(Math.round) as RGB
    }
  }
  return STOPS[STOPS.length - 1][1]
}
const HEAT_LUT: Uint32Array = (() => {
  const l = new Uint32Array(256)
  for (let i = 0; i < 256; i++) {
    const [r, g, b] = heat(i / 255)
    l[i] = rgbaU32(r, g, b, 255)
  }
  return l
})()

export function confMap(conf: Codes, into?: HTMLCanvasElement): HTMLCanvasElement {
  const { w, h, data } = conf
  const cv = makeCanvas(w, h, into)
  const ctx = cv.getContext('2d')!
  const img = ctx.createImageData(w, h)
  const buf = new Uint32Array(img.data.buffer)
  const n = w * h
  for (let i = 0; i < n; i++) buf[n - 1 - i] = HEAT_LUT[data[i]]
  ctx.putImageData(img, 0, 0)
  return cv
}

/** Sample a raw-convention raster at a rig-frame position (x forward, y left, metres). */
export function sampleRig(c: Codes, x: number, y: number): number | null {
  const r = Math.floor((x / 100) * c.h)
  const col = Math.floor(((y + 30) / 60) * c.w)
  if (r < 0 || r >= c.h || col < 0 || col >= c.w) return null
  return c.data[r * c.w + col]
}

/** Per-class IoU between two code rasters over cells seen in `gt` (pred resampled to gt by index). */
export function classIoU(gt: Codes, pred: Codes): { iou: (number | null)[]; mIoU: number | null } {
  const inter = new Float64Array(8)
  const uni = new Float64Array(8)
  const gcount = new Float64Array(8)
  const sx = pred.w / gt.w
  const sy = pred.h / gt.h
  for (let r = 0; r < gt.h; r++) {
    const pr = Math.min(pred.h - 1, Math.floor(r * sy)) * pred.w
    for (let c = 0; c < gt.w; c++) {
      const g = gt.data[r * gt.w + c]
      if (g === UNSEEN) continue
      const p = pred.data[pr + Math.min(pred.w - 1, Math.floor(c * sx))]
      if (g < 8) gcount[g]++
      if (g === p && g < 8) {
        inter[g]++
        uni[g]++
      } else {
        if (g < 8) uni[g]++
        if (p < 8) uni[p]++
      }
    }
  }
  const iou: (number | null)[] = []
  const vals: number[] = []
  for (let k = 0; k < 8; k++) {
    if (gcount[k] > 50) {
      const v = inter[k] / Math.max(1, uni[k])
      iou.push(v)
      if (k >= 1) vals.push(v)
    } else iou.push(null)
  }
  return { iou, mIoU: vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null }
}

export function hexOf(c: RGB | number[]): string {
  return `rgb(${c[0]},${c[1]},${c[2]})`
}
