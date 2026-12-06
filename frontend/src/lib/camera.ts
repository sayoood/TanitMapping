import type { CameraModel } from '../api'
import { Codes, makeCanvas, ClassStyle, UNSEEN } from './raster'

export interface CamMap {
  w: number
  h: number
  step: number
  idx: Int32Array // index into the 1000x600 GT grid (row*600+col) or -1
}

const cache = new Map<string, CamMap>()

/** For every (sub-sampled) image pixel: which ground cell (z = 0) of the ego BEV window does its viewing ray hit. */
export function buildCamMap(key: string, cam: CameraModel, step = 2): CamMap {
  const hit = cache.get(key)
  if (hit) return hit
  const [W, H] = cam.size
  const w = Math.ceil(W / step)
  const h = Math.ceil(H / step)
  const idx = new Int32Array(w * h).fill(-1)
  const fw = cam.fw
  const poly = (th: number) => {
    let r = 0
    for (let k = fw.length - 1; k >= 0; k--) r = r * th + fw[k]
    return r
  }
  const T = cam.T_rig_cam
  const tx = T[0][3]
  const ty = T[1][3]
  const tz = T[2][3]
  const rmax = poly(cam.max_theta)
  for (let j = 0; j < h; j++) {
    for (let i = 0; i < w; i++) {
      const u = i * step + (step - 1) / 2
      const v = j * step + (step - 1) / 2
      const dx = u - cam.pp[0]
      const dy = v - cam.pp[1]
      const r = Math.hypot(dx, dy)
      if (r > rmax) continue
      let lo = 0
      let hi = cam.max_theta
      for (let it = 0; it < 26; it++) {
        const mid = (lo + hi) / 2
        if (poly(mid) < r) lo = mid
        else hi = mid
      }
      const th = (lo + hi) / 2
      const s = Math.sin(th)
      const cx = r > 1e-9 ? (s * dx) / r : 0
      const cy = r > 1e-9 ? (s * dy) / r : 0
      const cz = Math.cos(th)
      const rz = T[2][0] * cx + T[2][1] * cy + T[2][2] * cz
      if (rz > -1e-4) continue
      const sc = -tz / rz
      const X = tx + sc * (T[0][0] * cx + T[0][1] * cy + T[0][2] * cz)
      const Y = ty + sc * (T[1][0] * cx + T[1][1] * cy + T[1][2] * cz)
      if (X < 0 || X >= 100 || Y < -30 || Y >= 30) continue
      idx[j * w + i] = Math.floor(X / 0.1) * 600 + Math.floor((Y + 30) / 0.1)
    }
  }
  const m = { w, h, step, idx }
  cache.set(key, m)
  return m
}

export function camLookup(map: CamMap, codes: Codes, i: number): number {
  const g = map.idx[i]
  if (g < 0) return -1
  const r = Math.floor(g / 600)
  const c = g - r * 600
  return codes.data[Math.floor((r * codes.h) / 1000) * codes.w + Math.floor((c * codes.w) / 600)]
}

/** Colourise a BEV class raster as seen from the camera (display orientation of the image, not rotated). */
export function camOverlay(map: CamMap, codes: Codes, st: ClassStyle, into?: HTMLCanvasElement): HTMLCanvasElement {
  const cv = makeCanvas(map.w, map.h, into)
  const ctx = cv.getContext('2d')!
  const img = ctx.createImageData(map.w, map.h)
  const buf = new Uint32Array(img.data.buffer)
  const a = Math.round(st.opacity * 255)
  const lut = new Uint32Array(256)
  for (let k = 0; k < 8; k++) {
    if (st.vis[k]) {
      const [r, g, b] = st.palette[k]
      lut[k] = ((a << 24) | (b << 16) | (g << 8) | r) >>> 0
    }
  }
  lut[UNSEEN] = 0
  for (let i = 0; i < map.idx.length; i++) {
    if (map.idx[i] < 0) continue
    buf[i] = lut[camLookup(map, codes, i)]
  }
  ctx.putImageData(img, 0, 0)
  return cv
}
