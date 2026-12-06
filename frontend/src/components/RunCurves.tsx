import { useMemo } from 'react'
import { LineChart, Series } from '../charts'
import { useApi } from '../api'

export interface RunLogParsed {
  loss: { x: number[]; y: number[] }
  val: { x: number[]; y: number[] }
  lastVal: number | null
  extras: Record<string, { x: number[]; y: number[] }>
  n: number
}

export function parseRunLog(recs: any[] | undefined): RunLogParsed {
  const out: RunLogParsed = { loss: { x: [], y: [] }, val: { x: [], y: [] }, lastVal: null, extras: {}, n: recs?.length ?? 0 }
  for (const r of recs ?? []) {
    if (r.val && typeof r.val === 'object') {
      const v = r.val.mIoU ?? r.val.mIoU_hidden ?? r.val.mIoU_all
      if (typeof v === 'number') {
        out.val.x.push(r.step)
        out.val.y.push(v)
        out.lastVal = v
      }
    } else if (typeof r.loss === 'number') {
      out.loss.x.push(r.step)
      out.loss.y.push(r.loss)
      for (const k of ['ce', 'dice', 'lr', 'it_s', 'mem_GB']) {
        if (typeof r[k] === 'number') {
          const e = (out.extras[k] ??= { x: [], y: [] })
          e.x.push(r.step)
          e.y.push(r[k])
        }
      }
    }
  }
  return out
}

export function useRunLog(name: string | null, tail = 600, poll = 0) {
  const { data, error, loading } = useApi<any[]>(name ? `/api/runs/${encodeURIComponent(name)}/log?tail=${tail}` : null, { poll })
  const parsed = useMemo(() => parseRunLog(data), [data])
  return { parsed, error, loading, raw: data }
}

export function RunCharts({ name, poll = 10000 }: { name: string; poll?: number }) {
  const { parsed, error, loading } = useRunLog(name, 3000, poll)
  if (error) return <div className="errbox">{error}</div>
  if (loading && !parsed.n) return <div className="dim">loading curves...</div>
  const s = (k: string, label: string, color?: string): Series[] => (parsed.extras[k] ? [{ name: label, color, x: parsed.extras[k].x, y: parsed.extras[k].y }] : [])
  return (
    <div className="grid2">
      <div>
        <div className="sub-h">Loss</div>
        <LineChart height={190} xLabel="step" series={[{ name: 'loss', x: parsed.loss.x, y: parsed.loss.y, color: '#4f8cff' }, ...s('ce', 'ce', '#f5a524'), ...s('dice', 'dice', '#3ecf8e')]} />
      </div>
      <div>
        <div className="sub-h">Validation mIoU</div>
        {parsed.val.x.length ? <LineChart height={190} xLabel="step" yMin={0} series={[{ name: 'val mIoU', x: parsed.val.x, y: parsed.val.y, color: '#3ecf8e' }]} /> : <div className="chart-empty" style={{ height: 190 }}>no validation records yet</div>}
      </div>
      {parsed.extras.lr && (
        <div>
          <div className="sub-h">Learning rate</div>
          <LineChart height={130} xLabel="step" series={s('lr', 'lr', '#b78cff')} yFmt={(v) => v.toExponential(1)} />
        </div>
      )}
      {parsed.extras.it_s && (
        <div>
          <div className="sub-h">Throughput (it/s)</div>
          <LineChart height={130} xLabel="step" series={s('it_s', 'it/s', '#4cc9f0')} />
        </div>
      )}
    </div>
  )
}
