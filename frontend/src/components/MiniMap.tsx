import { useEffect, useRef, useState } from 'react'
import { MosaicGeo, Poses } from '../api'
import { footprintWorld, nearestPose, windowWorld } from '../lib/world'
import { loadImage } from '../lib/raster'

/** Small world map: trajectory, current ego window / position, optional real-map mosaic. Click to seek. */
export function MiniMap({ sha, poses, t, onSeek, showMosaic }: { sha: string; poses: Poses | undefined; t: number; onSeek: (t: number) => void; showMosaic: boolean }) {
  const wrap = useRef<HTMLDivElement>(null)
  const cv = useRef<HTMLCanvasElement>(null)
  const [mosaic, setMosaic] = useState<{ img: HTMLImageElement; geo: MosaicGeo } | null>(null)
  const [mState, setMState] = useState<'idle' | 'loading' | 'err'>('idle')
  const [size, setSize] = useState({ w: 300, h: 200 })
  useEffect(() => {
    setMosaic(null)
    if (!showMosaic) {
      setMState('idle')
      return
    }
    let dead = false
    setMState('loading')
    Promise.all([fetch(`/api/clip/${sha}/mosaic.json`).then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status))))), loadImage(`/api/clip/${sha}/mosaic.png`)])
      .then(([geo, img]) => {
        if (!dead) {
          setMosaic({ img, geo })
          setMState('idle')
        }
      })
      .catch(() => !dead && setMState('err'))
    return () => {
      dead = true
    }
  }, [sha, showMosaic])
  useEffect(() => {
    const el = wrap.current
    if (!el) return
    const ro = new ResizeObserver(() => {
      if (wrap.current) setSize({ w: wrap.current.clientWidth, h: wrap.current.clientHeight })
    })
    ro.observe(el)
    return () => ro.disconnect()
  }, [])
  // world -> screen fit
  const fit = (() => {
    if (!poses) return null
    const pad = 60
    const x0 = Math.min(...poses.x) - pad
    const x1 = Math.max(...poses.x) + pad
    const y0 = Math.min(...poses.y) - pad
    const y1 = Math.max(...poses.y) + pad
    const sc = Math.min(size.w / (x1 - x0), size.h / (y1 - y0))
    const ox = (size.w - (x1 - x0) * sc) / 2
    const oy = (size.h - (y1 - y0) * sc) / 2
    return { sc, X: (x: number) => ox + (x - x0) * sc, Y: (y: number) => size.h - oy - (y - y0) * sc, inv: (px: number, py: number) => [x0 + (px - ox) / sc, y0 + (size.h - oy - py) / sc] as [number, number] }
  })()
  useEffect(() => {
    const c = cv.current!
    const dpr = window.devicePixelRatio || 1
    c.width = size.w * dpr
    c.height = size.h * dpr
    const ctx = c.getContext('2d')!
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.fillStyle = '#0a0c10'
    ctx.fillRect(0, 0, size.w, size.h)
    if (!poses || !fit) return
    const { X, Y, sc } = fit
    if (mosaic) {
      const g = mosaic.geo
      ctx.imageSmoothingEnabled = true
      ctx.globalAlpha = 0.9
      ctx.drawImage(mosaic.img, X(g.x0), Y(g.y0 + g.height * g.res), g.width * g.res * sc, g.height * g.res * sc)
      ctx.globalAlpha = 1
    }
    ctx.lineWidth = 2
    ctx.strokeStyle = '#4f8cff'
    ctx.beginPath()
    poses.x.forEach((x, i) => (i ? ctx.lineTo(X(x), Y(poses.y[i])) : ctx.moveTo(X(x), Y(poses.y[i]))))
    ctx.stroke()
    ctx.strokeStyle = '#ffffff'
    ctx.lineWidth = 1
    ctx.setLineDash([4, 3])
    ctx.beginPath()
    windowWorld(poses, t).forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))))
    ctx.closePath()
    ctx.stroke()
    ctx.setLineDash([])
    ctx.fillStyle = '#3ecf8e'
    ctx.beginPath()
    ctx.arc(X(poses.x[0]), Y(poses.y[0]), 3.5, 0, 7)
    ctx.fill()
    ctx.fillStyle = '#e5484d'
    ctx.beginPath()
    ctx.arc(X(poses.x[poses.x.length - 1]), Y(poses.y[poses.y.length - 1]), 3.5, 0, 7)
    ctx.fill()
    ctx.fillStyle = '#ffd23f'
    ctx.strokeStyle = '#000'
    ctx.lineWidth = 1
    ctx.beginPath()
    footprintWorld(poses, t).forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))))
    ctx.closePath()
    ctx.fill()
    ctx.beginPath()
    ctx.arc(X(poses.x[t]), Y(poses.y[t]), 4, 0, 7)
    ctx.fill()
    ctx.stroke()
    // 50 m scale bar
    ctx.strokeStyle = '#e6e9ef'
    ctx.lineWidth = 2
    ctx.beginPath()
    ctx.moveTo(10, size.h - 12)
    ctx.lineTo(10 + 50 * sc, size.h - 12)
    ctx.stroke()
    ctx.fillStyle = '#e6e9ef'
    ctx.font = '10px ui-monospace, Consolas, monospace'
    ctx.fillText('50 m', 10, size.h - 16)
  }, [poses, t, size, mosaic, fit?.sc])
  return (
    <div className="minimap" ref={wrap}>
      <canvas
        ref={cv}
        style={{ width: size.w, height: size.h, cursor: 'pointer' }}
        onClick={(e) => {
          if (!poses || !fit) return
          const r = e.currentTarget.getBoundingClientRect()
          const [X, Y] = fit.inv(e.clientX - r.left, e.clientY - r.top)
          onSeek(nearestPose(poses, X, Y))
        }}
      />
      {mState === 'loading' && <div className="mm-note">building real-map mosaic...</div>}
      {mState === 'err' && <div className="mm-note err">mosaic unavailable</div>}
      {!poses && <div className="mm-note">loading poses...</div>}
    </div>
  )
}
