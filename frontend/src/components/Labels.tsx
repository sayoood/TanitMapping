import { Label, LabelGeom } from '../api'
import { kindColor } from '../lib/draw'
import { useApp } from '../state'
import type { Overlay } from './BevPanel'

export interface LabelFields {
  kind: string
  severity: number
  classes: number[]
  note: string
}

export function LabelForm({ value, onChange }: { value: LabelFields; onChange: (v: LabelFields) => void }) {
  const { meta, style } = useApp()
  const kinds = meta?.label_kinds ?? ['anomaly', 'other']
  return (
    <div className="form">
      <label className="fld">
        <span>Kind</span>
        <select className="inp" value={value.kind} onChange={(e) => onChange({ ...value, kind: e.target.value })}>
          {kinds.map((k) => (
            <option key={k} value={k}>
              {k.replace(/_/g, ' ')}
            </option>
          ))}
        </select>
      </label>
      <div className="fld">
        <span>Severity</span>
        <div className="seg sm">
          {[1, 2, 3].map((s) => (
            <button key={s} className={value.severity === s ? 'on' : ''} onClick={() => onChange({ ...value, severity: s })}>
              {s === 1 ? '1 minor' : s === 2 ? '2 medium' : '3 severe'}
            </button>
          ))}
        </div>
      </div>
      <div className="fld">
        <span>Class tags</span>
        <div className="chips">
          {(meta?.classes ?? []).map((n, i) => {
            const on = value.classes.includes(i)
            return (
              <button
                key={i}
                className={`chip ${on ? 'on' : ''}`}
                onClick={() => onChange({ ...value, classes: on ? value.classes.filter((c) => c !== i) : [...value.classes, i].sort() })}
              >
                <i style={{ background: `rgb(${(style.palette[i] ?? [90, 90, 90]).join(',')})` }} />
                {n}
              </button>
            )
          })}
        </div>
      </div>
      <label className="fld">
        <span>Note</span>
        <textarea className="inp" rows={2} value={value.note} placeholder="what is wrong / interesting?" onChange={(e) => onChange({ ...value, note: e.target.value })} />
      </label>
    </div>
  )
}

export function labelOverlays(labels: Label[] | undefined, t: number, view: 'bev' | 'camera', activeId?: number | null): Overlay[] {
  return (labels ?? [])
    .filter((l) => l.view === view && l.geometry && t >= l.t_start && t <= l.t_end)
    .map((l) => ({ geom: l.geometry as LabelGeom, color: kindColor(l.kind), label: `${l.kind.replace(/_/g, ' ')} #${l.id}`, active: l.id === activeId }))
}

export function describeGeom(g: LabelGeom | null | undefined): string {
  if (!g) return 'no geometry'
  return g.type === 'Polygon' ? `polygon (${g.coords.length} pts)` : g.type === 'Rect' ? 'rectangle' : 'point'
}
