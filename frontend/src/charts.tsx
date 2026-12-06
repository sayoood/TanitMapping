import { ReactNode, useEffect, useMemo, useRef, useState } from 'react'

export function useWidth<T extends HTMLElement>(): [React.RefObject<T>, number] {
  const ref = useRef<T>(null)
  const [w, setW] = useState(300)
  useEffect(() => {
    const el = ref.current
    if (!el) return
    const ro = new ResizeObserver(() => setW(Math.max(40, Math.floor(el.clientWidth))))
    ro.observe(el)
    setW(Math.max(40, Math.floor(el.clientWidth)))
    return () => ro.disconnect()
  }, [])
  return [ref, w]
}

export const SERIES_COLORS = ['#4f8cff', '#f5a524', '#3ecf8e', '#e5484d', '#b78cff', '#4cc9f0', '#f78fb3', '#c8d04a']

export function Sparkline({ values, w = 120, h = 28, color = '#4f8cff', fill = true }: { values: (number | null)[]; w?: number; h?: number; color?: string; fill?: boolean }) {
  const v = values.filter((x): x is number => x != null && Number.isFinite(x))
  if (v.length < 2) return <svg width={w} height={h} className="spark" />
  const lo = Math.min(...v)
  const hi = Math.max(...v)
  const sx = (i: number) => (i / (values.length - 1)) * (w - 2) + 1
  const sy = (y: number) => h - 2 - ((y - lo) / (hi - lo || 1)) * (h - 4)
  let d = ''
  values.forEach((y, i) => {
    if (y == null || !Number.isFinite(y)) return
    d += `${d ? 'L' : 'M'}${sx(i).toFixed(1)},${sy(y).toFixed(1)}`
  })
  return (
    <svg width={w} height={h} className="spark">
      {fill && <path d={`${d}L${sx(values.length - 1)},${h}L${sx(0)},${h}Z`} fill={color} opacity={0.12} />}
      <path d={d} fill="none" stroke={color} strokeWidth={1.5} strokeLinejoin="round" />
    </svg>
  )
}

export interface Series {
  name: string
  color?: string
  x: number[]
  y: (number | null)[]
  dash?: string
}

function niceTicks(lo: number, hi: number, n = 5): number[] {
  if (!(hi > lo)) return [lo]
  const raw = (hi - lo) / n
  const p = Math.pow(10, Math.floor(Math.log10(raw)))
  const m = raw / p
  const step = (m < 1.5 ? 1 : m < 3 ? 2 : m < 7 ? 5 : 10) * p
  const out: number[] = []
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(+v.toPrecision(10))
  return out
}
const fmtTick = (v: number) => (Math.abs(v) >= 1000 ? (v / 1000).toFixed(v % 1000 ? 1 : 0) + 'k' : Math.abs(v) < 0.01 && v !== 0 ? v.toExponential(0) : String(+v.toFixed(3)))

/** Generic line chart with axes, legend, hover read-out, optional cursor and click/drag scrubbing. */
export function LineChart({
  series,
  height = 160,
  yMin,
  yMax,
  logY,
  xLabel,
  yLabel,
  cursorX,
  onScrub,
  xFmt,
  yFmt,
  compact,
  marks,
}: {
  series: Series[]
  height?: number
  yMin?: number
  yMax?: number
  logY?: boolean
  xLabel?: string
  yLabel?: string
  cursorX?: number
  onScrub?: (x: number) => void
  xFmt?: (x: number) => string
  yFmt?: (y: number) => string
  compact?: boolean
  marks?: { x0: number; x1: number; color: string }[]
}) {
  const [ref, W] = useWidth<HTMLDivElement>()
  const [hover, setHover] = useState<number | null>(null)
  const padL = compact ? 34 : 44
  const padR = 8
  const padT = 8
  const padB = compact ? 18 : 28
  const dragging = useRef(false)
  const all = series.flatMap((s) => s.y.filter((v): v is number => v != null && Number.isFinite(v) && (!logY || v > 0)))
  const xs = series.flatMap((s) => s.x)
  if (!xs.length || !all.length) {
    return (
      <div ref={ref} className="chart-empty" style={{ height }}>
        no data
      </div>
    )
  }
  const x0 = Math.min(...xs)
  const x1 = Math.max(...xs)
  const tf = logY ? Math.log10 : (v: number) => v
  let lo = yMin ?? Math.min(...all)
  let hi = yMax ?? Math.max(...all)
  if (hi === lo) {
    hi += 1
    lo -= 1
  }
  if (yMin == null && !logY) lo -= (hi - lo) * 0.04
  if (yMax == null && !logY) hi += (hi - lo) * 0.04
  const sx = (x: number) => padL + ((x - x0) / (x1 - x0 || 1)) * (W - padL - padR)
  const sy = (y: number) => padT + (1 - (tf(y) - tf(lo)) / (tf(hi) - tf(lo) || 1)) * (height - padT - padB)
  const yt = logY ? [lo, hi].flatMap((v) => [v]).concat([]) : niceTicks(lo, hi, compact ? 3 : 5)
  const xt = niceTicks(x0, x1, Math.max(2, Math.floor(W / 90)))
  const xAt = (clientX: number, el: Element) => {
    const r = el.getBoundingClientRect()
    return x0 + ((clientX - r.left - padL) / (W - padL - padR)) * (x1 - x0)
  }
  const path = (s: Series) => {
    let d = ''
    let pen = false
    s.x.forEach((x, i) => {
      const y = s.y[i]
      if (y == null || !Number.isFinite(y) || (logY && y <= 0)) {
        pen = false
        return
      }
      d += `${pen ? 'L' : 'M'}${sx(x).toFixed(1)},${sy(y).toFixed(1)}`
      pen = true
    })
    return d
  }
  const nearest = (s: Series, x: number) => {
    let bi = 0
    let bd = Infinity
    s.x.forEach((v, i) => {
      const d = Math.abs(v - x)
      if (d < bd) {
        bd = d
        bi = i
      }
    })
    return bi
  }
  const hx = hover
  return (
    <div ref={ref} style={{ position: 'relative', height }}>
      <svg
        width={W}
        height={height}
        className="chart"
        style={{ cursor: onScrub ? 'ew-resize' : 'crosshair', touchAction: 'none' }}
        onPointerDown={(e) => {
          if (!onScrub) return
          dragging.current = true
          ;(e.currentTarget as Element).setPointerCapture(e.pointerId)
          onScrub(xAt(e.clientX, e.currentTarget))
        }}
        onPointerMove={(e) => {
          const x = xAt(e.clientX, e.currentTarget)
          setHover(x)
          if (dragging.current && onScrub) onScrub(x)
        }}
        onPointerUp={() => (dragging.current = false)}
        onPointerLeave={() => setHover(null)}
      >
        {marks?.map((m, i) => (
          <rect key={i} x={sx(m.x0)} y={padT} width={Math.max(2, sx(m.x1) - sx(m.x0))} height={height - padT - padB} fill={m.color} opacity={0.14} />
        ))}
        {yt.map((v) => (
          <g key={v}>
            <line x1={padL} x2={W - padR} y1={sy(v)} y2={sy(v)} className="grid" />
            <text x={padL - 5} y={sy(v) + 3.5} textAnchor="end" className="tick">
              {yFmt ? yFmt(v) : fmtTick(v)}
            </text>
          </g>
        ))}
        {xt.map((v) => (
          <text key={v} x={sx(v)} y={height - padB + 13} textAnchor="middle" className="tick">
            {xFmt ? xFmt(v) : fmtTick(v)}
          </text>
        ))}
        {xLabel && !compact && (
          <text x={(padL + W - padR) / 2} y={height - 3} textAnchor="middle" className="tick">
            {xLabel}
          </text>
        )}
        {yLabel && !compact && (
          <text transform={`translate(10 ${height / 2}) rotate(-90)`} textAnchor="middle" className="tick">
            {yLabel}
          </text>
        )}
        {series.map((s, i) => (
          <path key={s.name} d={path(s)} fill="none" stroke={s.color ?? SERIES_COLORS[i % SERIES_COLORS.length]} strokeWidth={1.6} strokeDasharray={s.dash} strokeLinejoin="round" />
        ))}
        {cursorX != null && cursorX >= x0 && cursorX <= x1 && <line x1={sx(cursorX)} x2={sx(cursorX)} y1={padT} y2={height - padB} className="cursor" />}
        {hx != null && hx >= x0 && hx <= x1 && (
          <g>
            <line x1={sx(hx)} x2={sx(hx)} y1={padT} y2={height - padB} className="hover" />
            {series.map((s, i) => {
              const j = nearest(s, hx)
              const y = s.y[j]
              return y != null && Number.isFinite(y) ? <circle key={s.name} cx={sx(s.x[j])} cy={sy(y)} r={3} fill={s.color ?? SERIES_COLORS[i % SERIES_COLORS.length]} /> : null
            })}
          </g>
        )}
      </svg>
      {hx != null && hx >= x0 && hx <= x1 && (
        <div className="tip" style={{ left: Math.min(W - 130, Math.max(0, sx(hx) + 8)), top: 4 }}>
          <b>{xFmt ? xFmt(Math.round(hx)) : fmtTick(+hx.toFixed(2))}</b>
          {series.map((s, i) => {
            const j = nearest(s, hx)
            const y = s.y[j]
            return (
              <div key={s.name}>
                <i style={{ background: s.color ?? SERIES_COLORS[i % SERIES_COLORS.length] }} /> {s.name}: {y == null ? '-' : yFmt ? yFmt(y) : fmtTick(+y.toFixed(4))}
              </div>
            )
          })}
        </div>
      )}
      {!compact && series.length > 1 && (
        <div className="legend-row">
          {series.map((s, i) => (
            <span key={s.name}>
              <i style={{ background: s.color ?? SERIES_COLORS[i % SERIES_COLORS.length] }} /> {s.name}
            </span>
          ))}
        </div>
      )}
    </div>
  )
}

export interface BarItem {
  label: ReactNode
  value: number | null | undefined
  color?: string
  sub?: ReactNode
  value2?: number | null
}
/** Horizontal bars, values on a fixed 0..max scale. */
export function Bars({ items, max = 1, fmt = (v: number) => v.toFixed(3), color = '#4f8cff', color2 = '#f5a524', labelW = 120 }: { items: BarItem[]; max?: number; fmt?: (v: number) => string; color?: string; color2?: string; labelW?: number }) {
  return (
    <div className="bars">
      {items.map((it, i) => (
        <div className="bar-row" key={i} style={{ gridTemplateColumns: `${labelW}px 1fr 64px` }}>
          <span className="bar-l">{it.label}</span>
          <span className="bar-t">
            <span className="bar-f" style={{ width: `${Math.max(0, Math.min(1, (it.value ?? 0) / max)) * 100}%`, background: it.color ?? color }} />
            {it.value2 != null && <span className="bar-f b2" style={{ width: `${Math.max(0, Math.min(1, it.value2 / max)) * 100}%`, background: color2 }} />}
          </span>
          <span className="bar-v mono">{it.value == null || !Number.isFinite(it.value) ? '-' : fmt(it.value)}</span>
        </div>
      ))}
    </div>
  )
}

/** Retention-style vertical bars with a reference line. */
export function ColumnChart({ items, ref100 = 1, height = 220, fmt = (v: number) => (v * 100).toFixed(0) + '%', color = '#4f8cff' }: { items: { label: string; value: number | null; color?: string }[]; ref100?: number; height?: number; fmt?: (v: number) => string; color?: string }) {
  const [ref, W] = useWidth<HTMLDivElement>()
  const padL = 36
  const padB = 64
  const padT = 14
  const max = Math.max(1.05 * ref100, ...items.map((i) => i.value ?? 0))
  const bw = Math.max(6, (W - padL - 8) / Math.max(1, items.length))
  const sy = (v: number) => padT + (1 - v / max) * (height - padT - padB)
  return (
    <div ref={ref}>
      <svg width={W} height={height} className="chart">
        {niceTicks(0, max, 4).map((v) => (
          <g key={v}>
            <line x1={padL} x2={W - 4} y1={sy(v)} y2={sy(v)} className="grid" />
            <text x={padL - 5} y={sy(v) + 3.5} textAnchor="end" className="tick">
              {fmt(v)}
            </text>
          </g>
        ))}
        {items.map((it, i) => {
          const x = padL + i * bw + bw * 0.15
          const w = bw * 0.7
          const y = sy(it.value ?? 0)
          return (
            <g key={it.label}>
              <rect x={x} y={y} width={w} height={Math.max(0, sy(0) - y)} fill={it.color ?? color} rx={2} opacity={0.9}>
                <title>{`${it.label}: ${it.value == null ? '-' : fmt(it.value)}`}</title>
              </rect>
              {it.value != null && bw > 26 && (
                <text x={x + w / 2} y={y - 3} textAnchor="middle" className="tick">
                  {fmt(it.value)}
                </text>
              )}
              <text transform={`translate(${x + w / 2} ${height - padB + 10}) rotate(-40)`} textAnchor="end" className="tick">
                {it.label}
              </text>
            </g>
          )
        })}
        <line x1={padL} x2={W - 4} y1={sy(ref100)} y2={sy(ref100)} stroke="#f5a524" strokeDasharray="4 3" />
      </svg>
    </div>
  )
}

export function Radar({ axes, series, size = 280 }: { axes: string[]; series: { name: string; color: string; values: (number | null)[] }[]; size?: number }) {
  const c = size / 2
  const R = size / 2 - 44
  const n = axes.length
  const pt = (i: number, v: number) => {
    const a = (i / n) * Math.PI * 2 - Math.PI / 2
    return [c + Math.cos(a) * R * v, c + Math.sin(a) * R * v]
  }
  return (
    <svg width={size} height={size} className="chart" style={{ display: 'block', margin: '0 auto' }}>
      {[0.25, 0.5, 0.75, 1].map((r) => (
        <polygon key={r} points={axes.map((_, i) => pt(i, r).join(',')).join(' ')} fill="none" className="grid" />
      ))}
      {axes.map((a, i) => {
        const [x, y] = pt(i, 1.0)
        const [lx, ly] = pt(i, 1.2)
        return (
          <g key={a}>
            <line x1={c} y1={c} x2={x} y2={y} className="grid" />
            <text x={lx} y={ly + 3} textAnchor={lx < c - 4 ? 'end' : lx > c + 4 ? 'start' : 'middle'} className="tick">
              {a}
            </text>
          </g>
        )
      })}
      {series.map((s) => (
        <g key={s.name}>
          <polygon points={s.values.map((v, i) => pt(i, v ?? 0).join(',')).join(' ')} fill={s.color} fillOpacity={0.15} stroke={s.color} strokeWidth={1.6} />
          {s.values.map((v, i) => (v == null ? null : <circle key={i} cx={pt(i, v)[0]} cy={pt(i, v)[1]} r={2.5} fill={s.color} />))}
        </g>
      ))}
    </svg>
  )
}

export function Reliability({ conf, acc, count }: { conf: number[]; acc: number[]; count: number[] }) {
  const S = 260
  const pad = 34
  const tot = count.reduce((a, b) => a + b, 0) || 1
  const sx = (v: number) => pad + v * (S - pad - 8)
  const sy = (v: number) => S - pad - v * (S - pad - 8)
  const maxc = Math.max(...count, 1)
  const bw = (S - pad - 8) / Math.max(1, conf.length)
  return (
    <svg width={S} height={S} className="chart" style={{ maxWidth: '100%' }}>
      {[0, 0.25, 0.5, 0.75, 1].map((v) => (
        <g key={v}>
          <line x1={sx(0)} x2={sx(1)} y1={sy(v)} y2={sy(v)} className="grid" />
          <line y1={sy(0)} y2={sy(1)} x1={sx(v)} x2={sx(v)} className="grid" />
          <text x={pad - 5} y={sy(v) + 3} textAnchor="end" className="tick">
            {v}
          </text>
          <text x={sx(v)} y={S - pad + 12} textAnchor="middle" className="tick">
            {v}
          </text>
        </g>
      ))}
      {conf.map((c, i) => (
        <rect key={i} x={sx(i / conf.length) + 1} y={sy(0) - (count[i] / maxc) * 40} width={bw - 2} height={(count[i] / maxc) * 40} fill="#4f8cff" opacity={0.18} />
      ))}
      <line x1={sx(0)} y1={sy(0)} x2={sx(1)} y2={sy(1)} stroke="#8892a6" strokeDasharray="4 3" />
      <path d={conf.map((c, i) => (count[i] > 0 ? `${i ? 'L' : 'M'}${sx(c)},${sy(acc[i])}` : '')).join('')} fill="none" stroke="#f5a524" strokeWidth={1.8} />
      {conf.map((c, i) => (count[i] > 0 ? <circle key={i} cx={sx(c)} cy={sy(acc[i])} r={2.6} fill="#f5a524"><title>{`conf ${c.toFixed(2)} acc ${acc[i].toFixed(3)} (${((count[i] / tot) * 100).toFixed(1)}% of cells)`}</title></circle> : null))}
      <text x={(pad + S) / 2} y={S - 4} textAnchor="middle" className="tick">
        confidence
      </text>
      <text transform={`translate(9 ${S / 2}) rotate(-90)`} textAnchor="middle" className="tick">
        accuracy
      </text>
    </svg>
  )
}

export function useMemoSeries<T>(f: () => T, deps: unknown[]): T {
  // eslint-disable-next-line react-hooks/exhaustive-deps
  return useMemo(f, deps)
}
