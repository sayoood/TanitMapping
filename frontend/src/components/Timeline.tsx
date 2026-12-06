import { ReactNode, useRef } from 'react'
import { FrameIou } from '../api'
import { LineChart, Series } from '../charts'
import { Seg } from '../ui'

export const SPEEDS = ['0.25', '0.5', '1', '2', '4']
export interface Range {
  t0: number
  t1: number
  color: string
  title?: string
}

interface Props {
  T: number
  t: number
  onSeek: (t: number) => void
  playing: boolean
  onToggle: () => void
  speed: number
  onSpeed: (s: number) => void
  inMark?: number | null
  outMark?: number | null
  ranges?: Range[]
  iou?: FrameIou | null
  iouNote?: string
  extra?: ReactNode
  fps?: number
}

const MODE_COLORS: Record<string, string> = { m1: '#4f8cff', m2: '#f5a524', m3: '#3ecf8e' }

export function Timeline(p: Props) {
  const track = useRef<HTMLDivElement>(null)
  const drag = useRef(false)
  const fps = p.fps ?? 10
  const seek = (clientX: number) => {
    const r = track.current!.getBoundingClientRect()
    p.onSeek(Math.round(Math.max(0, Math.min(1, (clientX - r.left) / r.width)) * (p.T - 1)))
  }
  const pos = (t: number) => `${(t / Math.max(1, p.T - 1)) * 100}%`
  const series: Series[] = []
  if (p.iou?.frames) {
    for (const m of ['m1', 'm2', 'm3']) {
      const v = p.iou[m] as (number | null)[] | undefined
      if (v) series.push({ name: m, color: MODE_COLORS[m], x: p.iou.frames, y: v })
    }
  }
  return (
    <div className="timeline">
      <div className="tl-ctl">
        <button className="btn sm" onClick={() => p.onSeek(0)} title="First frame (Home)">
          {'\u23EE'}
        </button>
        <button className="btn sm" onClick={() => p.onSeek(Math.max(0, p.t - 1))} title="Previous frame (Left)">
          {'\u25C0'}
        </button>
        <button className="btn primary play" onClick={p.onToggle} title="Play / pause (Space)">
          {p.playing ? '\u23F8' : '\u25B6'}
        </button>
        <button className="btn sm" onClick={() => p.onSeek(Math.min(p.T - 1, p.t + 1))} title="Next frame (Right)">
          {'\u25B6'}
        </button>
        <button className="btn sm" onClick={() => p.onSeek(p.T - 1)} title="Last frame (End)">
          {'\u23ED'}
        </button>
        <Seg small options={SPEEDS.map((s) => ({ value: s, label: s + '\u00D7' }))} value={String(p.speed)} onChange={(v) => p.onSpeed(+v)} />
        <span className="tl-time mono">
          frame {p.t} / {p.T - 1} &middot; {(p.t / fps).toFixed(1)} s
        </span>
        <span className="grow" />
        {p.extra}
      </div>
      <div
        className="tl-track"
        ref={track}
        onPointerDown={(e) => {
          drag.current = true
          ;(e.currentTarget as Element).setPointerCapture(e.pointerId)
          seek(e.clientX)
        }}
        onPointerMove={(e) => drag.current && seek(e.clientX)}
        onPointerUp={() => (drag.current = false)}
      >
        <div className="tl-rail" />
        {(p.ranges ?? []).map((r, i) => (
          <div key={i} className="tl-range" title={r.title} style={{ left: pos(r.t0), width: `max(4px, calc(${pos(r.t1)} - ${pos(r.t0)}))`, background: r.color }} />
        ))}
        {p.inMark != null && p.outMark != null && <div className="tl-sel" style={{ left: pos(Math.min(p.inMark, p.outMark)), width: `calc(${pos(Math.abs(p.outMark - p.inMark))})` }} />}
        {p.inMark != null && <div className="tl-mark in" style={{ left: pos(p.inMark) }} title="In mark" />}
        {p.outMark != null && <div className="tl-mark out" style={{ left: pos(p.outMark) }} title="Out mark" />}
        <div className="tl-head" style={{ left: pos(p.t) }} />
      </div>
      <div className="tl-chart">
        {series.length ? (
          <LineChart series={series} height={96} yMin={0} yMax={1} compact cursorX={p.t} onScrub={(x) => p.onSeek(Math.max(0, Math.min(p.T - 1, Math.round(x))))} yFmt={(v) => v.toFixed(2)} xFmt={(v) => String(Math.round(v))} />
        ) : (
          <div className="tl-chart-empty">{p.iouNote ?? 'Per-frame mIoU appears here when a prediction source with saved predictions is selected.'}</div>
        )}
      </div>
    </div>
  )
}
