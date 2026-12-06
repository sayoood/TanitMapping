import { ReactNode, useEffect, useMemo, useRef, useState } from 'react'
import { CameraModel, frameUrl, LabelGeom, predUrl, useApi } from '../api'
import { buildCamMap, camLookup, camOverlay } from '../lib/camera'
import { dClosePoly, dDown, dKey, dMove, DrawState, dUp, newDraw, strokeGeom, Tool } from '../lib/draw'
import { Codes, loadCodes, loadImage } from '../lib/raster'
import { useApp } from '../state'
import { Spinner } from '../ui'
import type { Overlay } from './BevPanel'

export interface CamOverlaySpec {
  kind: 'none' | 'gt' | 'pred'
  mode?: string
  src?: string | null
}
interface Props {
  sha: string
  t: number
  overlay: CamOverlaySpec
  tool?: Tool
  onShape?: (g: LabelGeom) => void
  draft?: LabelGeom | null
  shapes?: Overlay[]
  header?: ReactNode
}

/** Camera frame (960x540 px) with optional BEV-layer overlay (ground-plane projection) and pixel-space drawing. */
export function CameraView(p: Props) {
  const { style, meta } = useApp()
  const wrap = useRef<HTMLDivElement>(null)
  const cv = useRef<HTMLCanvasElement>(null)
  const [img, setImg] = useState<HTMLImageElement | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [codes, setCodes] = useState<{ key: string; c: Codes } | null>(null)
  const [ovMsg, setOvMsg] = useState<string | null>(null)
  const ovCanvas = useRef<HTMLCanvasElement>(document.createElement('canvas'))
  const [ovRev, setOvRev] = useState(0)
  const view = useRef({ cx: 480, cy: 270, k: 1, cursor: null as null | { x: number; y: number } })
  const size = useRef({ w: 300, h: 200, dpr: 1 })
  const draw = useRef<DrawState>(newDraw())
  const pan = useRef<{ x: number; y: number } | null>(null)
  const hovered = useRef(false)
  const raf = useRef(0)
  const props = useRef(p)
  props.current = p
  const st = useRef({ img, ov: false })

  const camUrl = p.overlay.kind !== 'none' ? `/api/clip/${p.sha}/camera` : null
  const cam = useApi<CameraModel>(camUrl)
  const map = useMemo(() => (cam.data ? buildCamMap(p.sha, cam.data) : null), [cam.data, p.sha])

  useEffect(() => {
    let dead = false
    setLoading(true)
    loadImage(frameUrl(p.sha, p.t, 'image.jpg'))
      .then((im) => {
        if (!dead) {
          setImg(im)
          setErr(null)
        }
      })
      .catch((e) => !dead && setErr(String(e.message ?? e)))
      .finally(() => !dead && setLoading(false))
    return () => {
      dead = true
    }
  }, [p.sha, p.t])
  // prefetch next frames
  useEffect(() => {
    for (let k = 1; k <= 4; k++) loadImage(frameUrl(p.sha, p.t + k, 'image.jpg')).catch(() => undefined)
  }, [p.sha, p.t])

  const ovKey = p.overlay.kind === 'none' ? '' : p.overlay.kind === 'gt' ? `gt${p.t}` : `${p.overlay.src}/${p.overlay.mode}/${p.t}`
  useEffect(() => {
    if (p.overlay.kind === 'none') {
      setCodes(null)
      setOvMsg(null)
      return
    }
    let url: string
    if (p.overlay.kind === 'gt') url = frameUrl(p.sha, p.t, 'gt.png')
    else if (!p.overlay.src) {
      setCodes(null)
      setOvMsg('No prediction source selected')
      return
    } else url = predUrl(p.sha, p.t, p.overlay.src, p.overlay.mode ?? 'm1', 'cls')
    let dead = false
    loadCodes(url)
      .then((c) => {
        if (!dead) {
          setCodes({ key: ovKey, c })
          setOvMsg(null)
        }
      })
      .catch((e) => {
        if (!dead) {
          setCodes(null)
          setOvMsg(String(e.message ?? e).startsWith('404') ? 'No saved prediction for this frame' : String(e.message ?? e))
        }
      })
    return () => {
      dead = true
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ovKey, p.sha])
  useEffect(() => {
    if (map && codes && codes.key === ovKey) {
      camOverlay(map, codes.c, style, ovCanvas.current)
      st.current.ov = true
    } else st.current.ov = false
    setOvRev((r) => r + 1)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map, codes, style, ovKey])

  const paint = () => {
    raf.current = 0
    const c = cv.current
    if (!c) return
    const { w: W, h: H, dpr } = size.current
    const ctx = c.getContext('2d')!
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.fillStyle = '#07090c'
    ctx.fillRect(0, 0, W, H)
    const im = st.current.img
    if (!im) return
    const v = view.current
    const base = Math.min(W / im.naturalWidth, H / im.naturalHeight)
    const sc = base * v.k
    const X = (x: number) => W / 2 + (x - v.cx) * sc
    const Y = (y: number) => H / 2 + (y - v.cy) * sc
    ctx.imageSmoothingEnabled = sc < 1.5
    ctx.drawImage(im, X(0), Y(0), im.naturalWidth * sc, im.naturalHeight * sc)
    if (st.current.ov) {
      ctx.imageSmoothingEnabled = false
      ctx.drawImage(ovCanvas.current, X(0), Y(0), im.naturalWidth * sc, im.naturalHeight * sc)
    }
    const tf = (q: number[]): [number, number] => [X(q[0]), Y(q[1])]
    const { shapes, draft, tool } = props.current
    ctx.font = '11px system-ui, sans-serif'
    for (const o of shapes ?? []) {
      strokeGeom(ctx, o.geom, tf, { color: o.color, fill: o.color + (o.active ? '55' : '2a'), width: o.active ? 2.5 : 1.6 })
      if (o.label) {
        const [sx, sy] = tf(o.geom.coords[0])
        ctx.fillStyle = o.color
        ctx.fillText(o.label, sx + 6, sy - 6)
      }
    }
    if (draft) strokeGeom(ctx, draft, tf, { color: '#fff', fill: 'rgba(255,255,255,.12)', dash: [5, 4] })
    const ds = draw.current
    if (tool === 'polygon' && ds.pts.length) {
      const pts = ds.cur ? [...ds.pts, ds.cur] : ds.pts
      ctx.strokeStyle = '#fff'
      ctx.setLineDash([4, 3])
      ctx.beginPath()
      pts.forEach((q, i) => (i ? ctx.lineTo(...tf(q)) : ctx.moveTo(...tf(q))))
      ctx.stroke()
      ctx.setLineDash([])
    } else if (tool === 'rect' && ds.drag && ds.pts.length === 2) strokeGeom(ctx, { type: 'Rect', coords: ds.pts }, tf, { color: '#fff', dash: [4, 3] })
    // cursor read-out
    if (v.cursor) {
      const cu = v.cursor
      let line = `px ${cu.x.toFixed(0)}, ${cu.y.toFixed(0)}`
      const m = map
      const cd = codes
      if (m && cd && st.current.ov && cu.x >= 0 && cu.y >= 0) {
        const i = Math.floor(cu.y / m.step) * m.w + Math.floor(cu.x / m.step)
        if (i >= 0 && i < m.idx.length) {
          const code = camLookup(m, cd.c, i)
          if (code >= 0) line += `   ${code === 255 ? 'unseen' : code + ' ' + (meta?.classes[code] ?? '')}`
        }
      }
      ctx.font = '11px ui-monospace, Consolas, monospace'
      const bw = ctx.measureText(line).width + 12
      ctx.fillStyle = 'rgba(8,10,14,.82)'
      ctx.fillRect(6, H - 24, bw, 18)
      ctx.fillStyle = '#e6e9ef'
      ctx.fillText(line, 12, H - 11)
    }
  }
  const schedule = () => {
    if (!raf.current) raf.current = requestAnimationFrame(paint)
  }
  useEffect(() => {
    st.current.img = img
    schedule()
  }, [img])
  useEffect(() => {
    schedule()
  })
  useEffect(() => {
    const el = wrap.current!
    const c = cv.current!
    const resize = () => {
      const dpr = window.devicePixelRatio || 1
      const w = Math.max(10, el.clientWidth)
      const h = Math.max(10, el.clientHeight)
      size.current = { w, h, dpr }
      c.width = Math.round(w * dpr)
      c.height = Math.round(h * dpr)
      c.style.width = w + 'px'
      c.style.height = h + 'px'
      schedule()
    }
    const ro = new ResizeObserver(resize)
    ro.observe(el)
    resize()
    const wheel = (e: WheelEvent) => {
      e.preventDefault()
      const im = st.current.img
      if (!im) return
      const r = c.getBoundingClientRect()
      const { w, h } = size.current
      const v = view.current
      const base = Math.min(w / im.naturalWidth, h / im.naturalHeight)
      const px = e.clientX - r.left
      const py = e.clientY - r.top
      const xc = v.cx + (px - w / 2) / (base * v.k)
      const yc = v.cy + (py - h / 2) / (base * v.k)
      const k = Math.max(0.8, Math.min(30, v.k * Math.exp(-e.deltaY * 0.0016)))
      v.k = k
      v.cx = xc - (px - w / 2) / (base * k)
      v.cy = yc - (py - h / 2) / (base * k)
      schedule()
    }
    c.addEventListener('wheel', wheel, { passive: false })
    const key = (e: KeyboardEvent) => {
      const { tool, onShape } = props.current
      if (!tool || tool === 'none' || (!hovered.current && !draw.current.pts.length)) return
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
      c.removeEventListener('wheel', wheel)
      window.removeEventListener('keydown', key)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])
  useEffect(() => {
    if (!p.tool || p.tool === 'none') draw.current = newDraw()
  }, [p.tool])

  const toImg = (e: React.PointerEvent) => {
    const im = st.current.img
    const r = cv.current!.getBoundingClientRect()
    const { w, h } = size.current
    const v = view.current
    const base = im ? Math.min(w / im.naturalWidth, h / im.naturalHeight) : 1
    const sc = base * v.k
    return { x: v.cx + (e.clientX - r.left - w / 2) / sc, y: v.cy + (e.clientY - r.top - h / 2) / sc, sc }
  }
  const drawing = !!p.tool && p.tool !== 'none'

  return (
    <div className="bevp cam">
      <div className="bevp-h">
        <span className="bevp-t">Camera</span>
        <span className="bevp-x">{p.header}</span>
        {(loading || (camUrl && cam.loading && !cam.data)) && <Spinner small />}
        <button
          className="btn ghost sm"
          title="Reset zoom"
          onClick={() => {
            view.current = { ...view.current, cx: 480, cy: 270, k: 1 }
            schedule()
          }}
        >
          {'\u2316'}
        </button>
      </div>
      <div className="bevp-b" ref={wrap} style={{ cursor: drawing ? 'crosshair' : 'grab' }}>
        <canvas
          ref={cv}
          onContextMenu={(e) => e.preventDefault()}
          onPointerEnter={() => (hovered.current = true)}
          onPointerLeave={() => {
            hovered.current = false
            view.current.cursor = null
            schedule()
          }}
          onPointerDown={(e) => {
            ;(e.currentTarget as Element).setPointerCapture(e.pointerId)
            const d = toImg(e)
            if (drawing && e.button === 0) {
              const g = dDown(p.tool!, draw.current, [d.x, d.y])
              if (g && p.onShape) p.onShape(g)
              schedule()
            } else pan.current = { x: e.clientX, y: e.clientY }
          }}
          onPointerMove={(e) => {
            const d = toImg(e)
            const v = view.current
            if (pan.current) {
              v.cx -= (e.clientX - pan.current.x) / d.sc
              v.cy -= (e.clientY - pan.current.y) / d.sc
              pan.current = { x: e.clientX, y: e.clientY }
            }
            if (drawing) dMove(p.tool!, draw.current, [d.x, d.y])
            v.cursor = { x: d.x, y: d.y }
            schedule()
          }}
          onPointerUp={(e) => {
            pan.current = null
            if (drawing && e.button === 0) {
              const d = toImg(e)
              const g = dUp(p.tool!, draw.current, [d.x, d.y])
              if (g && p.onShape) p.onShape(g)
              schedule()
            }
          }}
          onDoubleClick={() => {
            if (drawing) {
              if (p.tool === 'polygon') {
                const g = dClosePoly(draw.current)
                if (g && p.onShape) p.onShape(g)
                schedule()
              }
            } else {
              view.current = { ...view.current, cx: 480, cy: 270, k: 1 }
              schedule()
            }
          }}
        />
        {err && !img && (
          <div className="bevp-msg err">
            <b>Camera frame unavailable</b>
            <span>{err}</span>
          </div>
        )}
        {(ovMsg || cam.error) && p.overlay.kind !== 'none' && (
          <div className="bevp-msg top info">
            <b>{ovMsg ?? cam.error}</b>
          </div>
        )}
      </div>
    </div>
  )
}
