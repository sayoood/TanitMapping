import { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom'
import { ClipMeta, Label, MosaicGeo, Poses, useApi } from '../api'
import { ClipPicker } from '../components/ClipPicker'
import { strokeGeom, kindColor } from '../lib/draw'
import { Codes, loadCodes, loadImage, UNSEEN } from '../lib/raster'
import { footprintWorld, nearestPose, rigToWorld, windowWorld } from '../lib/world'
import { useApp } from '../state'
import { Empty, ErrorBox, Kbd, Seg, Spinner, useHotkeys } from '../ui'

interface GtWorld {
  canvas: HTMLCanvasElement
  wM: number // metres covered in x (canvas width)
  hM: number
  ox: number
  oy: number
}

function buildGtWorld(c: Codes, origin: number[], res: number, transposed: boolean, palette: number[][], vis: boolean[], alpha: number): GtWorld {
  // raster [rows, cols]; hypothesis A: rows = x, cols = y (north-up canvas: x right, y up). B: rows = y, cols = x.
  const { w: cols, h: rows, data } = c
  const cw = transposed ? cols : rows
  const ch = transposed ? rows : cols
  const cv = document.createElement('canvas')
  cv.width = cw
  cv.height = ch
  const ctx = cv.getContext('2d')!
  const img = ctx.createImageData(cw, ch)
  const buf = new Uint32Array(img.data.buffer)
  const lut = new Uint32Array(256)
  const a = Math.round(alpha * 255)
  for (let k = 0; k < 8; k++) if (vis[k]) lut[k] = ((a << 24) | (palette[k][2] << 16) | (palette[k][1] << 8) | palette[k][0]) >>> 0
  lut[UNSEEN] = 0
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      const v = lut[data[i * cols + j]]
      if (!v) continue
      if (transposed) buf[(rows - 1 - i) * cw + j] = v
      else buf[(cols - 1 - j) * cw + i] = v
    }
  }
  ctx.putImageData(img, 0, 0)
  return { canvas: cv, wM: cw * res, hM: ch * res, ox: origin[0], oy: origin[1] }
}

export default function WorldMap() {
  const { sha: shaParam } = useParams()
  const sha = shaParam ?? null
  const nav = useNavigate()
  const [sp, setSp] = useSearchParams()
  const { style, toast } = useApp()
  const clip = useApi<ClipMeta>(sha ? `/api/clip/${sha}` : null)
  const poses = useApi<Poses>(sha ? `/api/clip/${sha}/poses` : null)
  const labels = useApi<Label[]>(sha ? `/api/labels?sha12=${sha}` : null)
  const T = clip.data?.T ?? 0
  const [t, setT] = useState(() => parseInt(sp.get('t') ?? '0') || 0)
  const [playing, setPlaying] = useState(false)
  const [opts, setOpts] = useState({ mosaic: true, traj: true, win: true, labels: true, gt: false, gtT: false, gtFx: false, gtFy: false, gtAlpha: 0.6 })
  const [tool, setTool] = useState<'pan' | 'measure'>('pan')
  const [measure, setMeasure] = useState<[number, number][]>([])
  const [mosaic, setMosaic] = useState<{ img: HTMLImageElement; geo: MosaicGeo } | null>(null)
  const [mState, setMState] = useState<'idle' | 'loading' | 'err'>('idle')
  const [mErr, setMErr] = useState('')
  const [gtCodes, setGtCodes] = useState<{ c: Codes; origin: number[]; res: number } | null>(null)
  const [gtState, setGtState] = useState<'idle' | 'loading' | 'err'>('idle')
  const [help, setHelp] = useState(false)

  useEffect(() => {
    if (playing) return
    const id = window.setTimeout(() => setSp((p) => { const n = new URLSearchParams(p); n.set('t', String(t)); return n }, { replace: true }), 250)
    return () => clearTimeout(id)
  }, [t, playing, setSp])
  useEffect(() => {
    if (!playing || !T) return
    const id = window.setInterval(() => setT((x) => (x + 1 >= T ? (setPlaying(false), x) : x + 1)), 100)
    return () => clearInterval(id)
  }, [playing, T])

  useEffect(() => {
    setMosaic(null)
    if (!sha) return
    let dead = false
    setMState('loading')
    Promise.all([
      fetch(`/api/clip/${sha}/mosaic.json`).then(async (r) => (r.ok ? r.json() : Promise.reject(new Error(`${r.status} ${(await r.text()).slice(0, 200)}`)))),
      loadImage(`/api/clip/${sha}/mosaic.png`),
    ])
      .then(([geo, img]) => {
        if (!dead) {
          setMosaic({ img, geo })
          setMState('idle')
        }
      })
      .catch((e) => {
        if (!dead) {
          setMState('err')
          setMErr(String(e.message ?? e))
        }
      })
    return () => {
      dead = true
    }
  }, [sha])
  useEffect(() => {
    setGtCodes(null)
    if (!sha || !opts.gt) {
      setGtState('idle')
      return
    }
    let dead = false
    setGtState('loading')
    Promise.all([loadCodes(`/api/clip/${sha}/worldmap_gt.png`), fetch(`/api/clip/${sha}/worldmap_gt.json`).then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))])
      .then(([c, j]) => !dead && (setGtCodes({ c, origin: j.origin, res: j.res }), setGtState('idle')))
      .catch(() => !dead && setGtState('err'))
    return () => {
      dead = true
    }
  }, [sha, opts.gt])
  const gtWorld = useMemo(() => (gtCodes ? buildGtWorld(gtCodes.c, gtCodes.origin, gtCodes.res, opts.gtT, style.palette, style.vis, opts.gtAlpha) : null), [gtCodes, opts.gtT, opts.gtAlpha, style])

  // ------------------------------------------------------------- canvas
  const wrap = useRef<HTMLDivElement>(null)
  const cv = useRef<HTMLCanvasElement>(null)
  const view = useRef({ cx: 0, cy: 0, sc: 1, fitted: '' as string, cursor: null as null | [number, number] })
  const size = useRef({ w: 600, h: 400, dpr: 1 })
  const raf = useRef(0)
  const pan = useRef<{ x: number; y: number; moved: number } | null>(null)
  const live = useRef({ opts, mosaic, gtWorld, poses: poses.data, labels: labels.data, t, measure, tool })
  live.current = { opts, mosaic, gtWorld, poses: poses.data, labels: labels.data, t, measure, tool }
  const schedule = () => {
    if (!raf.current) raf.current = requestAnimationFrame(paint)
  }
  const fit = () => {
    const P = live.current.poses
    if (!P) return
    const { w, h } = size.current
    const x0 = Math.min(...P.x) - 60
    const x1 = Math.max(...P.x) + 60
    const y0 = Math.min(...P.y) - 60
    const y1 = Math.max(...P.y) + 60
    view.current.sc = Math.min(w / (x1 - x0), h / (y1 - y0)) * 0.95
    view.current.cx = (x0 + x1) / 2
    view.current.cy = (y0 + y1) / 2
  }
  function paint() {
    raf.current = 0
    const c = cv.current
    if (!c) return
    const { w: W, h: H, dpr } = size.current
    const ctx = c.getContext('2d')!
    const v = view.current
    const L = live.current
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.fillStyle = '#07090c'
    ctx.fillRect(0, 0, W, H)
    const X = (x: number) => W / 2 + (x - v.cx) * v.sc
    const Y = (y: number) => H / 2 - (y - v.cy) * v.sc
    // grid
    {
      const steps = [10, 20, 50, 100, 200, 500]
      const step = steps.find((s) => s * v.sc >= 60) ?? 500
      ctx.strokeStyle = 'rgba(255,255,255,.07)'
      ctx.lineWidth = 1
      ctx.font = '10px ui-monospace, Consolas, monospace'
      ctx.fillStyle = 'rgba(255,255,255,.4)'
      const xa = v.cx - W / 2 / v.sc
      const xb = v.cx + W / 2 / v.sc
      const ya = v.cy - H / 2 / v.sc
      const yb = v.cy + H / 2 / v.sc
      for (let x = Math.ceil(xa / step) * step; x < xb; x += step) {
        ctx.beginPath()
        ctx.moveTo(Math.round(X(x)) + 0.5, 0)
        ctx.lineTo(Math.round(X(x)) + 0.5, H)
        ctx.stroke()
        ctx.fillText(`${x}`, X(x) + 3, 11)
      }
      for (let y = Math.ceil(ya / step) * step; y < yb; y += step) {
        ctx.beginPath()
        ctx.moveTo(0, Math.round(Y(y)) + 0.5)
        ctx.lineTo(W, Math.round(Y(y)) + 0.5)
        ctx.stroke()
        ctx.fillText(`${y}`, 3, Y(y) - 3)
      }
    }
    if (L.opts.mosaic && L.mosaic) {
      const g = L.mosaic.geo
      ctx.imageSmoothingEnabled = g.res * v.sc < 1
      ctx.drawImage(L.mosaic.img, X(g.x0), Y(g.y0 + g.height * g.res), g.width * g.res * v.sc, g.height * g.res * v.sc)
    }
    if (L.opts.gt && L.gtWorld) {
      const g = L.gtWorld
      ctx.save()
      ctx.imageSmoothingEnabled = false
      const cxw = g.ox + g.wM / 2
      const cyw = g.oy + g.hM / 2
      ctx.translate(X(cxw), Y(cyw))
      ctx.scale(L.opts.gtFx ? -1 : 1, L.opts.gtFy ? -1 : 1)
      ctx.drawImage(g.canvas, (-g.wM / 2) * v.sc, (-g.hM / 2) * v.sc, g.wM * v.sc, g.hM * v.sc)
      ctx.restore()
    }
    const P = L.poses
    if (P) {
      if (L.opts.traj) {
        ctx.lineWidth = 2
        ctx.strokeStyle = '#4f8cff'
        ctx.beginPath()
        P.x.forEach((x, i) => (i ? ctx.lineTo(X(x), Y(P.y[i])) : ctx.moveTo(X(x), Y(P.y[i]))))
        ctx.stroke()
        ctx.fillStyle = '#3ecf8e'
        ctx.beginPath()
        ctx.arc(X(P.x[0]), Y(P.y[0]), 4, 0, 7)
        ctx.fill()
        ctx.fillStyle = '#e5484d'
        ctx.beginPath()
        ctx.arc(X(P.x[P.x.length - 1]), Y(P.y[P.x.length - 1]), 4, 0, 7)
        ctx.fill()
      }
      const t = Math.min(L.t, P.x.length - 1)
      if (L.opts.win) {
        ctx.strokeStyle = 'rgba(255,255,255,.85)'
        ctx.setLineDash([6, 4])
        ctx.lineWidth = 1.2
        ctx.beginPath()
        windowWorld(P, t).forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))))
        ctx.closePath()
        ctx.stroke()
        ctx.setLineDash([])
      }
      if (L.opts.labels) {
        for (const l of L.labels ?? []) {
          if (l.view !== 'bev' || !l.geometry) continue
          const i = Math.min(l.t_start, P.x.length - 1)
          const g = { ...l.geometry, coords: l.geometry.coords.map((q) => rigToWorld(P, i, q[0], q[1])) }
          strokeGeom(ctx, g, (q) => [X(q[0]), Y(q[1])], { color: kindColor(l.kind), fill: kindColor(l.kind) + '40', width: 2 })
          ctx.fillStyle = kindColor(l.kind)
          ctx.font = '11px system-ui'
          const [sx, sy] = [X(g.coords[0][0]), Y(g.coords[0][1])]
          ctx.fillText(`#${l.id} ${l.kind}`, sx + 6, sy - 6)
        }
      }
      ctx.beginPath()
      footprintWorld(P, t).forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))))
      ctx.closePath()
      ctx.fillStyle = '#ffd23f'
      ctx.strokeStyle = '#000'
      ctx.lineWidth = 1
      ctx.fill()
      ctx.stroke()
      ctx.beginPath()
      ctx.arc(X(P.x[t]), Y(P.y[t]), Math.max(3, 1.2 * v.sc), 0, 7)
      ctx.fillStyle = 'rgba(255,210,63,.35)'
      ctx.fill()
    }
    // measure
    const m = L.measure
    if (m.length) {
      ctx.strokeStyle = '#ff5d73'
      ctx.fillStyle = '#ff5d73'
      ctx.lineWidth = 2
      ctx.beginPath()
      m.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))))
      if (v.cursor && L.tool === 'measure') ctx.lineTo(X(v.cursor[0]), Y(v.cursor[1]))
      ctx.stroke()
      ctx.font = '11px ui-monospace, Consolas, monospace'
      m.forEach(([x, y], i) => {
        ctx.beginPath()
        ctx.arc(X(x), Y(y), 3.5, 0, 7)
        ctx.fill()
        if (i) {
          const d = Math.hypot(x - m[i - 1][0], y - m[i - 1][1])
          ctx.fillText(`${d.toFixed(1)} m`, (X(x) + X(m[i - 1][0])) / 2 + 5, (Y(y) + Y(m[i - 1][1])) / 2 - 5)
        }
      })
    }
    // HUD
    const lines: string[] = []
    if (v.cursor) lines.push(`x ${v.cursor[0].toFixed(1)} m   y ${v.cursor[1].toFixed(1)} m`)
    if (m.length > 1) {
      let tot = 0
      for (let i = 1; i < m.length; i++) tot += Math.hypot(m[i][0] - m[i - 1][0], m[i][1] - m[i - 1][1])
      lines.push(`measure: ${tot.toFixed(1)} m (${m.length} pts)`)
    }
    if (lines.length) {
      ctx.font = '11px ui-monospace, Consolas, monospace'
      const bw = Math.max(...lines.map((l) => ctx.measureText(l).width)) + 14
      ctx.fillStyle = 'rgba(8,10,14,.85)'
      ctx.fillRect(8, H - lines.length * 16 - 12, bw, lines.length * 16 + 8)
      ctx.fillStyle = '#e6e9ef'
      lines.forEach((l, i) => ctx.fillText(l, 15, H - lines.length * 16 - 12 + 16 + i * 16 - 2))
    }
    // scale bar
    const steps = [1, 2, 5, 10, 20, 50, 100, 200, 500]
    const sb = steps.find((s) => s * v.sc >= 90) ?? 500
    ctx.strokeStyle = '#e6e9ef'
    ctx.lineWidth = 2
    ctx.beginPath()
    ctx.moveTo(W - 16 - sb * v.sc, H - 16)
    ctx.lineTo(W - 16, H - 16)
    ctx.stroke()
    ctx.textAlign = 'right'
    ctx.fillStyle = '#e6e9ef'
    ctx.fillText(`${sb} m`, W - 16, H - 22)
    ctx.textAlign = 'left'
  }
  useEffect(() => {
    schedule()
  })
  useEffect(() => {
    if (poses.data && view.current.fitted !== `${sha}:${mosaic ? 1 : 0}`) {
      view.current.fitted = `${sha}:${mosaic ? 1 : 0}`
      fit()
      schedule()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [poses.data, mosaic, sha])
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
      const r = c.getBoundingClientRect()
      const { w, h } = size.current
      const v = view.current
      const px = e.clientX - r.left
      const py = e.clientY - r.top
      const xw = v.cx + (px - w / 2) / v.sc
      const yw = v.cy - (py - h / 2) / v.sc
      v.sc = Math.max(0.05, Math.min(80, v.sc * Math.exp(-e.deltaY * 0.0016)))
      v.cx = xw - (px - w / 2) / v.sc
      v.cy = yw + (py - h / 2) / v.sc
      schedule()
    }
    c.addEventListener('wheel', wheel, { passive: false })
    return () => {
      ro.disconnect()
      c.removeEventListener('wheel', wheel)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])
  const toWorld = (e: React.PointerEvent): [number, number] => {
    const r = cv.current!.getBoundingClientRect()
    const { w, h } = size.current
    const v = view.current
    return [v.cx + (e.clientX - r.left - w / 2) / v.sc, v.cy - (e.clientY - r.top - h / 2) / v.sc]
  }
  useHotkeys((e) => {
    switch (e.key) {
      case ' ':
        setPlaying((p) => !p)
        return true
      case 'ArrowLeft':
        setT((x) => Math.max(0, x - (e.shiftKey ? 10 : 1)))
        return true
      case 'ArrowRight':
        setT((x) => Math.min(T - 1, x + (e.shiftKey ? 10 : 1)))
        return true
      case 'm':
        setTool((x) => (x === 'pan' ? 'measure' : 'pan'))
        return true
      case 'Escape':
        setMeasure([])
        return true
      case '0':
        fit()
        schedule()
        return true
    }
  }, [T])

  if (!sha)
    return (
      <div className="page">
        <Empty title="Choose a clip" hint="The world map shows the real-map mosaic of a whole clip with its trajectory.">
          <div style={{ marginTop: 12 }}>
            <ClipPicker value={null} onChange={(s) => nav(`/world/${s}`)} />
          </div>
        </Empty>
      </div>
    )
  const set = (k: keyof typeof opts, v: boolean | number) => setOpts((o) => ({ ...o, [k]: v }))
  return (
    <div className="world">
      <div className="toolbar">
        <ClipPicker value={sha} onChange={(s) => nav(`/world/${s}`)} />
        <Seg
          small
          value={tool}
          onChange={(v) => {
            setTool(v)
            if (v === 'pan') setMeasure([])
          }}
          options={[
            { value: 'pan', label: 'Pan' },
            { value: 'measure', label: 'Measure', title: 'Click points to measure distance (M); Esc clears' },
          ]}
        />
        {tool === 'measure' && measure.length > 0 && (
          <button className="btn sm" onClick={() => setMeasure([])}>
            clear
          </button>
        )}
        {(
          [
            ['mosaic', 'real map'],
            ['traj', 'trajectory'],
            ['win', 'ego window'],
            ['labels', 'labels'],
          ] as const
        ).map(([k, l]) => (
          <label key={k} className="chk">
            <input type="checkbox" checked={opts[k]} onChange={(e) => set(k, e.target.checked)} /> {l}
          </label>
        ))}
        <label className="chk" title="Experimental: axis convention of the GT world map is unverified">
          <input type="checkbox" checked={opts.gt} onChange={(e) => set('gt', e.target.checked)} /> GT world map <span className="tag warn">experimental</span>
        </label>
        {opts.gt && (
          <>
            <label className="chk">
              <input type="checkbox" checked={opts.gtT} onChange={(e) => set('gtT', e.target.checked)} /> transpose
            </label>
            <label className="chk">
              <input type="checkbox" checked={opts.gtFx} onChange={(e) => set('gtFx', e.target.checked)} /> flip x
            </label>
            <label className="chk">
              <input type="checkbox" checked={opts.gtFy} onChange={(e) => set('gtFy', e.target.checked)} /> flip y
            </label>
            <input type="range" min={0.1} max={1} step={0.05} value={opts.gtAlpha} onChange={(e) => set('gtAlpha', +e.target.value)} style={{ width: 80 }} title="GT opacity" />
            {gtState === 'loading' && <Spinner small />}
            {gtState === 'err' && <span className="tag bad">no GT world map for this clip</span>}
          </>
        )}
        <span className="grow" />
        <Link className="btn sm" to={`/replay/${sha}?t=${t}`}>
          Open in Replay
        </Link>
        <button className="btn sm ghost" onClick={() => (fit(), schedule())} title="Fit (0)">
          Fit
        </button>
      </div>
      {clip.error && <ErrorBox msg={clip.error} />}
      {mState === 'err' && <ErrorBox msg={`Real-map mosaic unavailable: ${mErr}`} />}
      <div className="world-canvas" ref={wrap}>
        <canvas
          ref={cv}
          style={{ cursor: tool === 'measure' ? 'crosshair' : 'grab' }}
          onContextMenu={(e) => {
            e.preventDefault()
            setMeasure([])
          }}
          onPointerDown={(e) => {
            ;(e.currentTarget as Element).setPointerCapture(e.pointerId)
            pan.current = { x: e.clientX, y: e.clientY, moved: 0 }
          }}
          onPointerMove={(e) => {
            const v = view.current
            v.cursor = toWorld(e)
            if (pan.current) {
              const dx = e.clientX - pan.current.x
              const dy = e.clientY - pan.current.y
              pan.current = { x: e.clientX, y: e.clientY, moved: pan.current.moved + Math.abs(dx) + Math.abs(dy) }
              v.cx -= dx / v.sc
              v.cy += dy / v.sc
            }
            schedule()
          }}
          onPointerUp={(e) => {
            const p0 = pan.current
            pan.current = null
            if (!p0 || p0.moved > 4) return
            const w = toWorld(e)
            if (tool === 'measure') setMeasure((m) => [...m, w])
            else if (poses.data) {
              const i = nearestPose(poses.data, w[0], w[1])
              if (Math.hypot(poses.data.x[i] - w[0], poses.data.y[i] - w[1]) * view.current.sc < 14) {
                setT(i)
                toast(`Frame ${i}`, 'info')
              }
            }
          }}
          onPointerLeave={() => {
            view.current.cursor = null
            schedule()
          }}
        />
        {mState === 'loading' && (
          <div className="world-load">
            <Spinner /> Building the real-map mosaic on the server (first load can take a few seconds)...
          </div>
        )}
        <div className="world-legend">
          <span>
            <i style={{ background: '#4f8cff' }} /> trajectory
          </span>
          <span>
            <i style={{ background: '#3ecf8e' }} /> start
          </span>
          <span>
            <i style={{ background: '#e5484d' }} /> end
          </span>
          <span>
            <i style={{ background: '#ffd23f' }} /> ego
          </span>
        </div>
      </div>
      <div className="world-bar">
        <button className="btn sm" onClick={() => setT((x) => Math.max(0, x - 1))}>
          {'\u25C0'}
        </button>
        <button className="btn primary sm" onClick={() => setPlaying((p) => !p)}>
          {playing ? '\u23F8' : '\u25B6'}
        </button>
        <button className="btn sm" onClick={() => setT((x) => Math.min(T - 1, x + 1))}>
          {'\u25B6'}
        </button>
        <input className="slider" type="range" min={0} max={Math.max(0, T - 1)} value={t} onChange={(e) => setT(+e.target.value)} />
        <span className="mono">
          frame {t} / {Math.max(0, T - 1)}
        </span>
        <span className="dim">
          <Kbd>Space</Kbd> <Kbd>{'\u2190'}</Kbd>
          <Kbd>{'\u2192'}</Kbd> <Kbd>M</Kbd> measure <Kbd>0</Kbd> fit
        </span>
      </div>
    </div>
  )
}
