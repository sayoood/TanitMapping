import { ERR_LEGEND } from '../lib/panels'
import { hexOf } from '../lib/raster'
import { useApp } from '../state'

/** Class legend with per-class visibility toggles (click = toggle, alt/double-click = solo) and opacity. */
export function Legend({ compact }: { compact?: boolean }) {
  const { meta, style, setVis, soloVis, setAllVis, setOpacity, setShowUnseen } = useApp()
  const names = meta?.classes ?? ['0', '1', '2', '3', '4', '5', '6', '7']
  return (
    <div className="legend">
      <div className="legend-list">
        {names.map((n, i) => (
          <button
            key={i}
            className={`legend-i ${style.vis[i] ? '' : 'off'}`}
            onClick={(e) => (e.altKey ? soloVis(i) : setVis(i, !style.vis[i]))}
            onDoubleClick={() => soloVis(i)}
            title={`${i} ${n} - click: toggle, double-click/alt: solo`}
          >
            <i style={{ background: hexOf(style.palette[i] ?? [90, 90, 90]) }} />
            <span>
              {i} {n}
            </span>
          </button>
        ))}
      </div>
      <div className="legend-ctl">
        <button className="btn sm ghost" onClick={() => setAllVis(true)}>
          all
        </button>
        <button className="btn sm ghost" onClick={() => setAllVis(false)}>
          none
        </button>
        <label className="chk" title="Draw unseen (255) cells as dark red">
          <input type="checkbox" checked={style.showUnseen} onChange={(e) => setShowUnseen(e.target.checked)} /> unseen
        </label>
      </div>
      {!compact && (
        <label className="range">
          <span>opacity</span>
          <input type="range" min={0.1} max={1} step={0.05} value={style.opacity} onChange={(e) => setOpacity(+e.target.value)} />
          <span className="mono">{Math.round(style.opacity * 100)}%</span>
        </label>
      )}
    </div>
  )
}

export function PanelLegend({ kind }: { kind: 'sem' | 'err' | 'dis' | 'conf' | 'none' }) {
  if (kind === 'err')
    return (
      <div className="mini-legend">
        {ERR_LEGEND.map((e) => (
          <span key={e.t}>
            <i style={{ background: hexOf(e.c) }} />
            {e.t}
          </span>
        ))}
      </div>
    )
  if (kind === 'dis')
    return (
      <div className="mini-legend">
        <span>
          <i style={{ background: '#ff3c5a' }} />
          differ
        </span>
        <span>
          <i style={{ background: '#444' }} />
          agree
        </span>
      </div>
    )
  if (kind === 'conf')
    return (
      <div className="mini-legend">
        <span>0</span>
        <i className="grad" />
        <span>1</span>
      </div>
    )
  return null
}
