import { LabelGeom } from '../api'
import { BevPanel } from './BevPanel'
import { labelOverlays } from './Labels'
import { PanelLegend } from './Legend'
import { usePanel } from './usePanel'
import { Tool } from '../lib/draw'
import { KIND_LABEL, needsSrc, PanelEnv, PanelKind, PanelSpec, specTitle } from '../lib/panels'
import { ViewSync } from '../lib/view'

const KINDS: PanelKind[] = ['gt', 'pred', 'err', 'dis', 'conf', 'ortho', 'blend']

export function PanelCell(props: {
  spec: PanelSpec
  env: PanelEnv
  sync: ViewSync
  modes: string[]
  tool?: Tool
  onShape?: (g: LabelGeom) => void
  overlays?: ReturnType<typeof labelOverlays>
  draft?: LabelGeom | null
  onChange: (s: PanelSpec) => void
  onRemove?: () => void
  fixed?: boolean
  title?: string
}) {
  const { spec, modes } = props
  const { build, loading, message } = usePanel(spec, props.env)
  const sel = (v: string | undefined, on: (v: string) => void, opts: string[]) => (
    <select className="inp sm" value={v} onChange={(e) => on(e.target.value)}>
      {opts.map((o) => (
        <option key={o}>{o}</option>
      ))}
    </select>
  )
  return (
    <BevPanel
      title={props.fixed ? (props.title ?? specTitle(spec)) : ''}
      headerExtra={
        props.fixed ? null : (
        <>
          <select
            className="inp sm"
            value={spec.kind}
            onChange={(e) => {
              const kind = e.target.value as PanelKind
              props.onChange({ kind, mode: kind === 'blend' ? 'gt' : spec.mode && spec.mode !== 'gt' ? spec.mode : modes[0] ?? 'm1', mode2: kind === 'dis' ? modes[1] ?? 'm2' : undefined })
            }}
          >
            {KINDS.map((k) => (
              <option key={k} value={k}>
                {KIND_LABEL[k]}
              </option>
            ))}
          </select>
          {(needsSrc(spec.kind) || spec.kind === 'blend') && sel(spec.mode ?? 'm1', (mode) => props.onChange({ ...spec, mode }), spec.kind === 'blend' ? ['gt', ...modes] : modes)}
          {spec.kind === 'dis' && <>vs {sel(spec.mode2 ?? 'm2', (mode2) => props.onChange({ ...spec, mode2 }), modes)}</>}
          {props.onRemove && (
            <button className="btn ghost sm" onClick={props.onRemove} title="Remove panel">
              {'\u2715'}
            </button>
          )}
        </>
        )
      }
      build={build}
      loading={loading}
      message={message}
      sync={props.sync}
      overlays={props.overlays}
      draft={props.draft ?? null}
      tool={props.tool}
      onShape={props.onShape}
      legend={build ? <PanelLegend kind={build.legend} /> : null}
    />
  )
}

