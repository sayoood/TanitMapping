import { ReactNode, useEffect, useRef } from 'react'
import { LabelGeom } from '../api'
import { dClosePoly, dDown, dKey, dMove, DrawState, dUp, newDraw, strokeGeom, Tool } from '../lib/draw'
import type { PanelBuild } from '../lib/panels'
import { baseScale, dispToRig, niceStep, rigToDisp, ViewSync, WIN_U, WIN_V } from '../lib/view'
import { Spinner } from '../ui'

export interface Overlay {
  geom: LabelGeom
  color: string
  label?: string
  active?: boolean
}
interface Props {
  title: ReactNode
  headerExtra?: ReactNode
  build: PanelBuild | null
  loading?: boolean
  message?: { title: string; hint?: string; tone?: 'info' | 'err' } | null
  sync: ViewSync
  overlays?: Overlay[]
  draft?: LabelGeom | null
  tool?: Tool
  onShape?: (g: LabelGeom) => void
  legend?: ReactNode
  egoYawDeg?: number
}

/** Pixel-accurate BEV canvas panel (driver view: forward up, left on the left) with synchronised zoom/pan. */
export function BevPanel(p: Props) {
  const wrap = useRef<HTMLDivElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const props = useRef(p)
  props.current = p
  const size = useRef({ w: 300, h: 300, dpr: 1 })
  const raf = useRef(0)
  const draw = useRef<DrawState>(newDraw())
  const hovered = useRef(false)
  const pan = useRef<{ x: number; y: number } | null>(null)

  const paint = () => {
    raf.current = 0
    const cv = canvas.current
    if (!cv) return
    const { w: W, h: H, dpr } = size.current
    const ctx = cv.getContext('2d')!
    const { sync, build, overlays, draft, tool } = props.current
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.fillStyle = '#07090c'
    ctx.fillRect(0, 0, W, H)
    const sc = baseScale(W, H) * sync.k
    const X = (u: number) => W / 2 + (u - sync.cx) * sc
    const Y = (v: number) => H / 2 + (v - sync.cy) * sc
    // data window
    ctx.fillStyle = '#0d1015'
    ctx.fillRect(X(0), Y(0), WIN_U * sc, WIN_V * sc)
    if (build) {
      for (const l of build.layers) {
        const pix = (WIN_U * sc) / (l.canvas.width || 1)
        ctx.imageSmoothingEnabled = pix < 0.9
        ctx.imageSmoothingQuality = 'medium'
        ctx.globalAlpha = l.alpha
        ctx.drawImage(l.canvas as CanvasImageSource, X(0), Y(0), WIN_U * sc, WIN_V * sc)
      }
      ctx.globalAlpha = 1
    }
    // metric grid
    ctx.save()
    ctx.lineWidth = 1
    ctx.font = '10px ui-monospace, Menlo, Consolas, monospace'
    for (let x = 0; x <= 100; x += 10) {
      const y = Math.round(Y(100 - x)) + 0.5
      ctx.strokeStyle = x === 0 ? 'rgba(255,255,255,.28)' : 'rgba(255,255,255,.13)'
      ctx.beginPath()
      ctx.moveTo(X(0), y)
      ctx.lineTo(X(WIN_U), y)
      ctx.stroke()
      if (x > 0) {
        ctx.fillStyle = 'rgba(255,255,255,.6)'
        ctx.fillText(`${x} m`, X(0) + 3, y - 3)
      }
    }
    for (let yy = -30; yy <= 30; yy += 10) {
      const x = Math.round(X(30 - yy)) + 0.5
      ctx.strokeStyle = yy === 0 ? 'rgba(255,255,255,.28)' : 'rgba(255,255,255,.13)'
      ctx.beginPath()
      ctx.moveTo(x, Y(0))
      ctx.lineTo(x, Y(WIN_V))
      ctx.stroke()
      ctx.fillStyle = 'rgba(255,255,255,.6)'
      ctx.fillText(`${yy > 0 ? '+' : ''}${yy}`, x + 3, Y(WIN_V) - 3)
    }
    ctx.strokeStyle = 'rgba(255,255,255,.35)'
    ctx.strokeRect(X(0) + 0.5, Y(0) + 0.5, WIN_U * sc, WIN_V * sc)
    ctx.restore()
    // ego vehicle (rear axle at x = 0; ~4.8 m x 1.9 m)
    {
      const poly: [number, number][] = [
        [-1.0, -0.95],
        [3.2, -0.95],
        [3.8, 0],
        [3.2, 0.95],
        [-1.0, 0.95],
      ]
      ctx.beginPath()
      poly.forEach(([x, y], i) => {
        const [u, v] = rigToDisp(x, y)
        if (i) ctx.lineTo(X(u), Y(v))
        else ctx.moveTo(X(u), Y(v))
      })
      ctx.closePath()
      ctx.fillStyle = 'rgba(79,140,255,.35)'
      ctx.strokeStyle = '#8ab4ff'
      ctx.lineWidth = 1.5
      ctx.fill()
      ctx.stroke()
    }
    const toScreen = (q: number[]): [number, number] => {
      const [u, v] = rigToDisp(q[0], q[1])
      return [X(u), Y(v)]
    }
    ctx.font = '11px system-ui, sans-serif'
    for (const o of overlays ?? []) {
      strokeGeom(ctx, o.geom, toScreen, { color: o.color, fill: o.color + (o.active ? '55' : '2a'), width: o.active ? 2.5 : 1.6 })
      if (o.label) {
        const a = o.geom.type === 'Point' ? o.geom.coords[0] : o.geom.coords[0]
        const [sx, sy] = toScreen(a)
        ctx.fillStyle = o.color
        ctx.fillText(o.label, sx + 6, sy - 6)
      }
    }
    if (draft) strokeGeom(ctx, draft, toScreen, { color: '#ffffff', fill: 'rgba(255,255,255,.12)', dash: [5, 4] })
    // in-progress drawing
    const ds = draw.current
    if (tool && tool !== 'none') {
      if (tool === 'polygon' && ds.pts.length) {
        const pts = ds.cur ? [...ds.pts, ds.cur] : ds.pts
        ctx.strokeStyle = '#fff'
        ctx.lineWidth = 1.5
        ctx.setLineDash([4, 3])
        ctx.beginPath()
        pts.forEach((q, i) => {
          const [sx, sy] = toScreen(q)
          if (i) ctx.lineTo(sx, sy)
          else ctx.moveTo(sx, sy)
        })
        ctx.stroke()
        ctx.setLineDash([])
        ds.pts.forEach((q) => {
          const [sx, sy] = toScreen(q)
          ctx.fillStyle = '#fff'
          ctx.fillRect(sx - 3, sy - 3, 6, 6)
        })
      } else if (tool === 'rect' && ds.drag && ds.pts.length === 2) {
        strokeGeom(ctx, { type: 'Rect', coords: ds.pts }, toScreen, { color: '#fff', fill: 'rgba(255,255,255,.1)', dash: [4, 3] })
      }
    }
    // crosshair + readout
    const cur = sync.cursor
    if (cur) {
      ctx.strokeStyle = 'rgba(255,255,255,.45)'
      ctx.lineWidth = 1
      ctx.setLineDash([3, 3])
      ctx.beginPath()
      ctx.moveTo(X(cur.u) + 0.5, 0)
      ctx.lineTo(X(cur.u) + 0.5, H)
      ctx.moveTo(0, Y(cur.v) + 0.5)
      ctx.lineTo(W, Y(cur.v) + 0.5)
      ctx.stroke()
      ctx.setLineDash([])
      const [x, y] = dispToRig(cur.u, cur.v)
      const lines = [`x ${x.toFixed(1)} m   y ${y.toFixed(1)} m`, ...(build ? build.sample(x, y) : [])]
      ctx.font = '11px ui-monospace, Menlo, Consolas, monospace'
      const bw = Math.max(...lines.map((l) => ctx.measureText(l).width)) + 14
      const bh = lines.length * 15 + 8
      ctx.fillStyle = 'rgba(8,10,14,.82)'
      ctx.fillRect(6, H - bh - 6, bw, bh)
      ctx.fillStyle = '#e6e9ef'
      lines.forEach((l, i) => ctx.fillText(l, 13, H - bh + 8 + i * 15 + 4))
    }
    // scale bar
    {
      const step = niceStep(sc)
      const len = step * sc
      ctx.strokeStyle = '#e6e9ef'
      ctx.lineWidth = 2
      ctx.beginPath()
      ctx.moveTo(W - 12 - len, H - 14)
      ctx.lineTo(W - 12, H - 14)
      ctx.moveTo(W - 12 - len, H - 18)
      ctx.lineTo(W - 12 - len, H - 10)
      ctx.moveTo(W - 12, H - 18)
      ctx.lineTo(W - 12, H - 10)
      ctx.stroke()
      ctx.fillStyle = '#e6e9ef'
      ctx.font = '11px ui-monospace, Menlo, Consolas, monospace'
      ctx.textAlign = 'right'
      ctx.fillText(`${step} m`, W - 12, H - 22)
      ctx.textAlign = 'left'
    }
  }
  const schedule = () => {
    if (!raf.current) raf.current = requestAnimationFrame(paint)
  }

  useEffect(() => {
    const el = wrap.current!
    const cv = canvas.current!
    const resize = () => {
      const dpr = window.devicePixelRatio || 1
      const w = Math.max(10, el.clientWidth)
      const h = Math.max(10, el.clientHeight)
      size.current = { w, h, dpr }
      cv.width = Math.round(w * dpr)
      cv.height = Math.round(h * dpr)
      cv.style.width = w + 'px'
      cv.style.height = h + 'px'
      schedule()
    }
    const ro = new ResizeObserver(resize)
    ro.observe(el)
    resize()
    const unsub = props.current.sync.subscribe(schedule)
    const wheel = (e: WheelEvent) => {
      e.preventDefault()
      const { sync } = props.current
      const r = cv.getBoundingClientRect()
      const px = e.clientX - r.left
      const py = e.clientY - r.top
      const { w, h } = size.current
      const sc0 = baseScale(w, h) * sync.k
      const uc = sync.cx + (px - w / 2) / sc0
      const vc = sync.cy + (py - h / 2) / sc0
      const k = Math.max(0.6, Math.min(60, sync.k * Math.exp(-e.deltaY * 0.0016)))
      const sc1 = baseScale(w, h) * k
      sync.set({ k, cx: uc - (px - w / 2) / sc1, cy: vc - (py - h / 2) / sc1 })
    }
    cv.addEventListener('wheel', wheel, { passive: false })
    const key = (e: KeyboardEvent) => {
      const { tool, onShape } = props.current
      if (!tool || tool === 'none' || (!hovered.current && !draw.current.pts.length)) return
      const el = e.target as HTMLElement
      if (el && ['INPUT', 'TEXTAREA', 'SELECT'].includes(el.tagName)) return
      const r = dKey(tool, draw.current, e.key)
      if (r.geom && onShape) onShape(r.geom)
      if (r.geom || r.cancel) {
        e.preventDefault()
        schedule()
      }
    }
    window.addEventListener('keydown', key)
    return () => {
      ro.disconnect()
      unsub()
      cv.removeEventListener('wheel', wheel)
      window.removeEventListener('keydown', key)
      cancelAnimationFrame(raf.current)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [p.sync])

  useEffect(() => {
    if (!p.tool || p.tool === 'none') draw.current = newDraw()
    schedule()
  })

  const toDisp = (e: React.PointerEvent) => {
    const r = canvas.current!.getBoundingClientRect()
    const { w, h } = size.current
    const { sync } = props.current
    const sc = baseScale(w, h) * sync.k
    return { u: sync.cx + (e.clientX - r.left - w / 2) / sc, v: sync.cy + (e.clientY - r.top - h / 2) / sc, sc }
  }
  const drawing = () => !!p.tool && p.tool !== 'none'

  return (
    <div className="bevp">
      <div className="bevp-h">
        <span className="bevp-t">{p.title}</span>
        <span className="bevp-x">{p.headerExtra}</span>
        {p.loading && <Spinner small />}
        <button className="btn ghost sm" title="Reset zoom (double-click / 0)" onClick={() => p.sync.reset()}>
          {'\u2316'}
        </button>
      </div>
      <div className="bevp-b" ref={wrap} style={{ cursor: drawing() ? 'crosshair' : 'grab' }}>
        <canvas
          ref={canvas}
          onContextMenu={(e) => e.preventDefault()}
          onPointerEnter={() => (hovered.current = true)}
          onPointerLeave={() => {
            hovered.current = false
            p.sync.setCursor(null)
          }}
          onPointerDown={(e) => {
            const d = toDisp(e)
            ;(e.currentTarget as Element).setPointerCapture(e.pointerId)
            if (drawing() && e.button === 0) {
              const [x, y] = dispToRig(d.u, d.v)
              const g = dDown(p.tool!, draw.current, [x, y])
              if (g && p.onShape) p.onShape(g)
              schedule()
            } else {
              pan.current = { x: e.clientX, y: e.clientY }
            }
          }}
          onPointerMove={(e) => {
            const d = toDisp(e)
            if (pan.current) {
              const dx = e.clientX - pan.current.x
              const dy = e.clientY - pan.current.y
              pan.current = { x: e.clientX, y: e.clientY }
              p.sync.set({ cx: p.sync.cx - dx / d.sc, cy: p.sync.cy - dy / d.sc })
            }
            if (drawing()) {
              const [x, y] = dispToRig(d.u, d.v)
              dMove(p.tool!, draw.current, [x, y])
            }
            p.sync.setCursor({ u: d.u, v: d.v })
          }}
          onPointerUp={(e) => {
            pan.current = null
            if (drawing() && e.button === 0) {
              const d = toDisp(e)
              const [x, y] = dispToRig(d.u, d.v)
              const g = dUp(p.tool!, draw.current, [x, y])
              if (g && p.onShape) p.onShape(g)
              schedule()
            }
          }}
          onDoubleClick={() => {
            if (drawing()) {
              if (p.tool === 'polygon') {
                const g = dClosePoly(draw.current)
                if (g && p.onShape) p.onShape(g)
                schedule()
              }
            } else p.sync.reset()
          }}
        />
        {p.message && !p.build && (
          <div className={`bevp-msg ${p.message.tone ?? 'info'}`}>
            <b>{p.message.title}</b>
            {p.message.hint && <span>{p.message.hint}</span>}
          </div>
        )}
        {p.message && p.build && (
          <div className={`bevp-msg top ${p.message.tone ?? 'info'}`}>
            <b>{p.message.title}</b>
          </div>
        )}
        {p.legend && <div className="bevp-legend">{p.legend}</div>}
      </div>
    </div>
  )
}
