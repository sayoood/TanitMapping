import type { LabelGeom } from '../api'

export type Tool = 'none' | 'polygon' | 'rect' | 'point'
export interface DrawState {
  pts: number[][]
  cur: number[] | null
  drag: boolean
}
export const newDraw = (): DrawState => ({ pts: [], cur: null, drag: false })

export function dDown(tool: Tool, st: DrawState, p: number[]): LabelGeom | null {
  if (tool === 'polygon') {
    st.pts.push(p)
  } else if (tool === 'rect') {
    st.pts = [p, p]
    st.drag = true
  } else if (tool === 'point') {
    return { type: 'Point', coords: [p] }
  }
  return null
}
export function dMove(tool: Tool, st: DrawState, p: number[]) {
  st.cur = p
  if (tool === 'rect' && st.drag) st.pts[1] = p
}
export function dUp(tool: Tool, st: DrawState, p: number[]): LabelGeom | null {
  if (tool === 'rect' && st.drag) {
    st.drag = false
    const [a] = st.pts
    st.pts = []
    if (Math.abs(a[0] - p[0]) + Math.abs(a[1] - p[1]) < 1e-6) return null
    return {
      type: 'Rect',
      coords: [
        [Math.min(a[0], p[0]), Math.min(a[1], p[1])],
        [Math.max(a[0], p[0]), Math.max(a[1], p[1])],
      ],
    }
  }
  return null
}
export function dClosePoly(st: DrawState): LabelGeom | null {
  // remove duplicated trailing points produced by a double click
  const pts = st.pts.filter((p, i, a) => i === 0 || Math.hypot(p[0] - a[i - 1][0], p[1] - a[i - 1][1]) > 1e-9)
  st.pts = []
  return pts.length >= 3 ? { type: 'Polygon', coords: pts } : null
}
export function dKey(tool: Tool, st: DrawState, key: string): { geom?: LabelGeom | null; cancel?: boolean } {
  if (key === 'Escape') {
    st.pts = []
    st.drag = false
    return { cancel: true }
  }
  if (tool === 'polygon') {
    if (key === 'Enter') return { geom: dClosePoly(st) }
    if (key === 'Backspace') st.pts.pop()
  }
  return {}
}

/** Draw a label geometry through a transform (world -> screen). */
export function strokeGeom(
  ctx: CanvasRenderingContext2D,
  g: LabelGeom,
  tf: (p: number[]) => [number, number],
  opts: { color: string; fill?: string; dash?: number[]; width?: number },
) {
  ctx.save()
  ctx.strokeStyle = opts.color
  ctx.fillStyle = opts.fill ?? 'transparent'
  ctx.lineWidth = opts.width ?? 2
  ctx.setLineDash(opts.dash ?? [])
  if (g.type === 'Point') {
    const [x, y] = tf(g.coords[0])
    ctx.beginPath()
    ctx.arc(x, y, 6, 0, Math.PI * 2)
    ctx.fill()
    ctx.stroke()
    ctx.beginPath()
    ctx.moveTo(x - 10, y)
    ctx.lineTo(x + 10, y)
    ctx.moveTo(x, y - 10)
    ctx.lineTo(x, y + 10)
    ctx.stroke()
  } else if (g.type === 'Rect') {
    const a = tf(g.coords[0])
    const b = tf(g.coords[1])
    ctx.beginPath()
    ctx.rect(Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.abs(a[0] - b[0]), Math.abs(a[1] - b[1]))
    ctx.fill()
    ctx.stroke()
  } else {
    ctx.beginPath()
    g.coords.forEach((p, i) => {
      const [x, y] = tf(p)
      if (i) ctx.lineTo(x, y)
      else ctx.moveTo(x, y)
    })
    ctx.closePath()
    ctx.fill()
    ctx.stroke()
  }
  ctx.restore()
}

export function geomAnchor(g: LabelGeom): number[] {
  const c = g.coords
  if (g.type === 'Point') return c[0]
  if (g.type === 'Rect') return [(c[0][0] + c[1][0]) / 2, (c[0][1] + c[1][1]) / 2]
  const s = c.reduce((a, p) => [a[0] + p[0], a[1] + p[1]], [0, 0])
  return [s[0] / c.length, s[1] / c.length]
}

export const KIND_COLORS: Record<string, string> = {
  anomaly: '#ff5d73',
  gt_error: '#ffb020',
  model_error: '#ff7a45',
  hallucination: '#c77dff',
  missed_element: '#4cc9f0',
  occlusion: '#9aa4b2',
  weather_light: '#7bd88f',
  construction: '#ffd23f',
  calibration_issue: '#f78fb3',
  ego_motion_issue: '#6ea8ff',
  interesting: '#5eead4',
  other: '#cbd5e1',
}
export const kindColor = (k: string) => KIND_COLORS[k] ?? '#cbd5e1'
