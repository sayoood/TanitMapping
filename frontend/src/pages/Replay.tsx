import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom'
import { ClipMeta, FrameIou, jsend, Label, LabelGeom, PredSource, Poses, useApi } from '../api'
import { PanelCell } from '../components/PanelCell'
import { CameraView, CamOverlaySpec } from '../components/CameraView'
import { ClipPicker } from '../components/ClipPicker'
import { LabelFields, LabelForm, labelOverlays, describeGeom } from '../components/Labels'
import { Legend } from '../components/Legend'
import { MiniMap } from '../components/MiniMap'
import { Timeline, Range } from '../components/Timeline'
import { kindColor, Tool } from '../lib/draw'
import { encodeSpecs, panelReady, parseSpecs, PanelEnv, PanelSpec, prefetchFrame } from '../lib/panels'
import { ViewSync } from '../lib/view'
import { useApp } from '../state'
import { Card, Empty, ErrorBox, Kbd, Modal, Seg, useHotkeys } from '../ui'

const MODES = ['m1', 'm2', 'm3']

export default function Replay() {
  const { sha: shaParam } = useParams()
  const nav = useNavigate()
  const [sp, setSp] = useSearchParams()
  const { meta, toast } = useApp()
  const sha = shaParam ?? null
  const clip = useApi<ClipMeta>(sha ? `/api/clip/${sha}` : null)
  const poses = useApi<Poses>(sha ? `/api/clip/${sha}/poses` : null)
  const sources = useApi<PredSource[]>('/api/pred_sources')
  const T = clip.data?.T ?? 0

  const [t, setT] = useState(() => Math.max(0, parseInt(sp.get('t') ?? '0') || 0))
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const sync = useRef(new ViewSync()).current
  const [helpOpen, setHelpOpen] = useState(false)
  const [mosaicOn, setMosaicOn] = useState(false)

  const clipSources = useMemo(() => (sources.data ?? []).filter((s) => !sha || s.clips.includes(sha)), [sources.data, sha])
  const srcParam = sp.get('src')
  const src = srcParam === '' ? null : srcParam ?? clipSources[0]?.id ?? null
  const src2Param = sp.get('src2')
  const src2 = src2Param || null
  const srcInfo = (sources.data ?? []).find((s) => s.id === src)
  const modes = srcInfo?.modes?.length ? srcInfo.modes : MODES
  const hasPreds = !!src
  const specs = useMemo(() => parseSpecs(sp.get('p'), hasPreds ? 'gt,pred:m1,err:m1,ortho' : 'gt,ortho,blend:gt'), [sp, hasPreds])
  const camParam = sp.get('cam') ?? 'none'
  const camOverlay: CamOverlaySpec = camParam === 'none' ? { kind: 'none' } : camParam === 'gt' ? { kind: 'gt' } : { kind: 'pred', mode: camParam.split(':')[1] ?? 'm1', src }

  const setParam = useCallback(
    (k: string, v: string | null) => {
      setSp(
        (prev) => {
          const n = new URLSearchParams(prev)
          if (v == null) n.delete(k)
          else n.set(k, v)
          return n
        },
        { replace: true },
      )
    },
    [setSp],
  )
  const setSpecs = (s: PanelSpec[]) => setParam('p', encodeSpecs(s))

  // keep t in the URL (debounced; paused only)
  useEffect(() => {
    if (playing) return
    const id = window.setTimeout(() => setParam('t', String(t)), 250)
    return () => window.clearTimeout(id)
  }, [t, playing, setParam])
  useEffect(() => {
    if (T && t > T - 1) setT(T - 1)
  }, [T, t])

  // ----- frame IoU
  const iouUrl = sha && src ? `/api/clip/${sha}/frame_iou?src=${encodeURIComponent(src)}` : null
  const iou = useApi<FrameIou>(iouUrl)
  const iouNote = !src ? undefined : iou.error ? 'Per-frame mIoU unavailable for this clip / source.' : iou.data && !iou.data.frames ? 'No per-frame data for this clip in this source.' : iou.loading ? 'Loading per-frame mIoU...' : undefined

  // ----- playback
  const tRef = useRef(t)
  tRef.current = t
  const live = useRef({ specs, sha, src, src2, T, speed })
  live.current = { specs, sha, src, src2, T, speed }
  useEffect(() => {
    if (!playing || !T) return
    let raf = 0
    let last = performance.now()
    let acc = 0
    const loop = (now: number) => {
      const L = live.current
      acc = Math.min(acc + (now - last) * L.speed, 400)
      last = now
      if (acc >= 100) {
        const nt = tRef.current + 1
        if (nt >= L.T) {
          setPlaying(false)
          return
        }
        const env = { sha: L.sha!, t: nt, src: L.src, src2: L.src2 }
        if (L.specs.every((s) => panelReady(s, env))) {
          acc -= 100
          tRef.current = nt
          setT(nt)
        }
      }
      raf = requestAnimationFrame(loop)
    }
    raf = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(raf)
  }, [playing, T, sha])
  useEffect(() => {
    if (!sha || !T) return
    const ahead = playing ? Math.min(18, Math.ceil(5 * speed) + 3) : 2
    for (let k = 1; k <= ahead && t + k < T; k++) prefetchFrame(specs, { sha, t: t + k, src, src2 })
    if (!playing && t > 0) prefetchFrame(specs, { sha, t: t - 1, src, src2 })
  }, [t, sha, T, specs, src, src2, playing, speed])

  // ----- labels
  const labelMode = sp.get('label') === '1'
  const labels = useApi<Label[]>(sha ? `/api/labels?sha12=${sha}` : null)
  const [tool, setTool] = useState<Tool>('polygon')
  const [draft, setDraft] = useState<{ geom: LabelGeom; view: 'bev' | 'camera' } | null>(null)
  const [fields, setFields] = useState<LabelFields>({ kind: 'anomaly', severity: 1, classes: [], note: '' })
  const [range, setRange] = useState<{ a: number | null; b: number | null }>({ a: null, b: null })
  const [editing, setEditing] = useState<Label | null>(null)
  const activeTool: Tool = labelMode ? tool : 'none'
  const onShape = (view: 'bev' | 'camera') => (g: LabelGeom) => {
    setDraft({ geom: g, view })
    setRange((r) => (r.a == null ? { a: tRef.current, b: tRef.current } : r))
  }
  const resetLabelForm = () => {
    setDraft(null)
    setEditing(null)
    setRange({ a: null, b: null })
    setFields((f) => ({ ...f, note: '' }))
  }
  const saveLabel = async () => {
    if (!sha) return
    const a = range.a ?? t
    const b = range.b ?? a
    const t_start = Math.min(a, b)
    const t_end = Math.max(a, b)
    try {
      if (editing) {
        await jsend('PUT', `/api/labels/${editing.id}`, { ...fields, t_start, t_end, ...(draft ? { geometry: draft.geom } : {}) })
        toast(`Label #${editing.id} updated`, 'ok')
      } else {
        if (!draft) {
          toast('Draw a shape first', 'err')
          return
        }
        const r = await jsend<{ id: number }>('POST', '/api/labels', { sha12: sha, t_start, t_end, ...fields, view: draft.view, geometry: draft.geom, source: 'mapping-tool' })
        toast(`Label #${r.id} saved`, 'ok')
      }
      resetLabelForm()
      labels.reload()
    } catch (e: any) {
      toast(`Save failed: ${e.message}`, 'err')
    }
  }
  const delLabel = async (l: Label) => {
    try {
      await jsend('DELETE', `/api/labels/${l.id}`)
      toast(`Label #${l.id} deleted`, 'ok')
      if (editing?.id === l.id) resetLabelForm()
      labels.reload()
    } catch (e: any) {
      toast(`Delete failed: ${e.message}`, 'err')
    }
  }
  const startEdit = (l: Label) => {
    setEditing(l)
    setDraft(null)
    setFields({ kind: l.kind, severity: l.severity, classes: l.classes, note: l.note })
    setRange({ a: l.t_start, b: l.t_end })
    setT(l.t_start)
  }
  // jump to a label from the URL
  const jumpId = sp.get('label_id')
  useEffect(() => {
    if (jumpId && labels.data) {
      const l = labels.data.find((x) => x.id === +jumpId)
      if (l) {
        setT(l.t_start)
        setSp((p) => {
          const n = new URLSearchParams(p)
          n.delete('label_id')
          n.set('label', '1')
          return n
        }, { replace: true })
        startEdit(l)
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jumpId, labels.data])

  const seek = useCallback((n: number) => setT(Math.max(0, Math.min((live.current.T || 1) - 1, Math.round(n)))), [])
  useHotkeys(
    (e) => {
      if (!T) return
      const step = e.shiftKey ? 10 : 1
      switch (e.key) {
        case ' ':
          setPlaying((p) => !p)
          return true
        case 'ArrowLeft':
          setPlaying(false)
          seek(tRef.current - step)
          return true
        case 'ArrowRight':
          setPlaying(false)
          seek(tRef.current + step)
          return true
        case 'Home':
          seek(0)
          return true
        case 'End':
          seek(T - 1)
          return true
        case '[':
        case ']': {
          const sp2 = [0.25, 0.5, 1, 2, 4]
          const i = sp2.indexOf(live.current.speed)
          setSpeed(sp2[Math.max(0, Math.min(4, i + (e.key === ']' ? 1 : -1)))])
          return true
        }
        case '0':
          sync.reset()
          return true
        case 'l':
        case 'L':
          setParam('label', labelMode ? null : '1')
          return true
        case 'i':
        case 'I':
          if (labelMode) {
            setRange((r) => ({ a: tRef.current, b: r.b ?? tRef.current }))
            return true
          }
          return
        case 'o':
        case 'O':
          if (labelMode) {
            setRange((r) => ({ a: r.a ?? tRef.current, b: tRef.current }))
            return true
          }
          return
        case '?':
          setHelpOpen((h) => !h)
          return true
      }
    },
    [T, labelMode],
  )

  // ----------------------------------------------------------------- render
  if (!sha)
    return (
      <div className="page">
        <Card title="Replay">
          <Empty title="Choose a clip" hint="Pick a clip here or open one from the Explorer.">
            <div style={{ marginTop: 12 }}>
              <ClipPicker value={null} onChange={(s) => nav(`/replay/${s}`)} />
            </div>
            <Link to="/explorer" className="btn" style={{ marginTop: 12 }}>
              Open Explorer
            </Link>
          </Empty>
        </Card>
      </div>
    )
  const env: PanelEnv = { sha, t, src, src2 }
  const bevLabels = labelOverlays(labels.data, t, 'bev', editing?.id)
  const camLabels = labelOverlays(labels.data, t, 'camera', editing?.id)
  const ranges: Range[] = (labels.data ?? []).map((l) => ({ t0: l.t_start, t1: l.t_end, color: kindColor(l.kind), title: `#${l.id} ${l.kind}` }))
  const cols = specs.length <= 4 ? specs.length : Math.ceil(specs.length / 2)

  return (
    <div className="replay">
      <div className="toolbar">
        <ClipPicker value={sha} onChange={(s) => nav(`/replay/${s}?${new URLSearchParams({ ...(src ? { src } : {}) }).toString()}`)} />
        {clip.data && (
          <span className="chips-inline">
            <span className="tag">{clip.data.split}</span>
            <span className="tag">rig {clip.data.rig}</span>
            <span className="tag">{clip.data.T} frames</span>
          </span>
        )}
        <label className="tb-f">
          <span>source</span>
          <select className="inp sm" value={src ?? ''} onChange={(e) => setParam('src', e.target.value)} title="Prediction source (suite/solution)">
            <option value="">{(sources.data ?? []).length ? 'none' : 'none available'}</option>
            {(sources.data ?? []).map((s) => (
              <option key={s.id} value={s.id}>
                {s.id}
                {s.clips.includes(sha) ? '' : ' (no preds for clip)'}
              </option>
            ))}
          </select>
        </label>
        <label className="tb-f">
          <span>source B</span>
          <select className="inp sm" value={src2 ?? ''} onChange={(e) => setParam('src2', e.target.value || null)} title="Second source for disagreement maps">
            <option value="">same as source</option>
            {(sources.data ?? []).map((s) => (
              <option key={s.id}>{s.id}</option>
            ))}
          </select>
        </label>
        <label className="tb-f">
          <span>camera overlay</span>
          <select className="inp sm" value={camParam} onChange={(e) => setParam('cam', e.target.value === 'none' ? null : e.target.value)}>
            <option value="none">none</option>
            <option value="gt">GT layer</option>
            {modes.map((m) => (
              <option key={m} value={`pred:${m}`}>
                pred {m}
              </option>
            ))}
          </select>
        </label>
        <span className="grow" />
        <button className="btn sm" onClick={() => setSpecs([...specs, { kind: 'gt' }])} title="Add BEV panel" disabled={specs.length >= 6}>
          + panel
        </button>
        <button className={`btn sm ${labelMode ? 'primary' : ''}`} onClick={() => setParam('label', labelMode ? null : '1')} title="Labeling mode (L)">
          Label
        </button>
        <Link className="btn sm" to={`/world/${sha}?t=${t}`} title="Open the world map at this frame">
          World map
        </Link>
        <button className="btn sm ghost" onClick={() => setHelpOpen(true)} title="Keyboard shortcuts (?)">
          ?
        </button>
      </div>
      {clip.error && <ErrorBox msg={`Clip: ${clip.error}`} retry={clip.reload} />}
      {clip.data && !clip.data.has_frames && (
        <ErrorBox msg="This clip has no camera frames on the server yet (GT only). Start a fetch_frames job in Pipelines; GT panels still work if the GT pack exists." />
      )}
      <div className="rp-main">
        <div className="rp-side">
          <CameraView
            sha={sha}
            t={t}
            overlay={camOverlay}
            tool={activeTool}
            onShape={onShape('camera')}
            draft={draft?.view === 'camera' ? draft.geom : null}
            shapes={camLabels}
          />
          {labelMode ? (
            <Card title={editing ? `Edit label #${editing.id}` : 'New label'} className="lbl-dock">
              <div className="fld">
                <span>Tool</span>
                <Seg
                  small
                  value={tool}
                  onChange={setTool}
                  options={[
                    { value: 'polygon', label: 'Polygon' },
                    { value: 'rect', label: 'Rect' },
                    { value: 'point', label: 'Point' },
                  ]}
                />
              </div>
              <div className="hint">
                Draw on a BEV panel (metres) or on the camera (pixels). Polygon: click points, double-click or <Kbd>Enter</Kbd> to close, <Kbd>Backspace</Kbd> undo, <Kbd>Esc</Kbd> cancel. Pan with right/middle mouse.
              </div>
              <div className="draft">
                {draft ? (
                  <>
                    <span className="tag ok">
                      {describeGeom(draft.geom)} on {draft.view}
                    </span>
                    <button className="btn ghost sm" onClick={() => setDraft(null)}>
                      clear
                    </button>
                  </>
                ) : (
                  <span className="dim">{editing ? 'geometry unchanged (draw to replace)' : 'no shape drawn yet'}</span>
                )}
              </div>
              <LabelForm value={fields} onChange={setFields} />
              <div className="fld">
                <span>Frame range</span>
                <div className="range-row">
                  <button className="btn sm" onClick={() => setRange((r) => ({ a: t, b: r.b ?? t }))}>
                    In <Kbd>I</Kbd>
                  </button>
                  <input className="inp sm num" type="number" value={range.a ?? t} min={0} max={T - 1} onChange={(e) => setRange((r) => ({ ...r, a: +e.target.value }))} />
                  <button className="btn sm" onClick={() => setRange((r) => ({ a: r.a ?? t, b: t }))}>
                    Out <Kbd>O</Kbd>
                  </button>
                  <input className="inp sm num" type="number" value={range.b ?? range.a ?? t} min={0} max={T - 1} onChange={(e) => setRange((r) => ({ ...r, b: +e.target.value }))} />
                </div>
              </div>
              <div className="row-btns">
                <button className="btn primary" onClick={saveLabel} disabled={!editing && !draft}>
                  {editing ? 'Update label' : 'Save label'}
                </button>
                {(editing || draft) && (
                  <button className="btn" onClick={resetLabelForm}>
                    Cancel
                  </button>
                )}
              </div>
              <div className="lbl-list">
                {(labels.data ?? []).map((l) => (
                  <div key={l.id} className={`lbl-i ${editing?.id === l.id ? 'on' : ''}`}>
                    <i style={{ background: kindColor(l.kind) }} />
                    <button className="lbl-main" onClick={() => startEdit(l)} title="Edit / jump">
                      <b>#{l.id}</b> {l.kind.replace(/_/g, ' ')} <span className="dim">{l.t_start === l.t_end ? `f${l.t_start}` : `f${l.t_start}-${l.t_end}`} - {l.view}</span>
                    </button>
                    <button className="btn ghost sm" onClick={() => delLabel(l)} title="Delete label">
                      {'\u2715'}
                    </button>
                  </div>
                ))}
                {labels.data && !labels.data.length && <div className="dim">No labels on this clip yet.</div>}
              </div>
            </Card>
          ) : (
            <Card title="Legend" className="legend-card">
              <Legend />
            </Card>
          )}
          <Card
            title="World map"
            actions={
              <label className="chk" title="Builds the clip real-map mosaic on the server (a few seconds the first time)">
                <input type="checkbox" checked={mosaicOn} onChange={(e) => setMosaicOn(e.target.checked)} /> real map
              </label>
            }
            flush
            className="mm-card"
          >
            <MiniMap sha={sha} poses={poses.data} t={t} onSeek={seek} showMosaic={mosaicOn} />
          </Card>
        </div>
        <div className="rp-panels" style={{ gridTemplateColumns: specs.length <= 4 ? `repeat(auto-fit, minmax(${specs.length > 2 ? 210 : 260}px, 1fr))` : `repeat(${Math.max(1, cols)}, minmax(0,1fr))` }}>
          {specs.map((s, i) => (
            <PanelCell
              key={i}
              spec={s}
              env={env}
              sync={sync}
              modes={modes}
              tool={activeTool}
              onShape={onShape('bev')}
              overlays={bevLabels}
              draft={draft?.view === 'bev' ? draft.geom : null}
              onChange={(ns) => setSpecs(specs.map((x, j) => (j === i ? ns : x)))}
              onRemove={specs.length > 1 ? () => setSpecs(specs.filter((_, j) => j !== i)) : undefined}
            />
          ))}
        </div>
      </div>
      <Timeline
        T={T || 1}
        t={t}
        onSeek={(n) => {
          seek(n)
        }}
        playing={playing}
        onToggle={() => setPlaying((p) => !p)}
        speed={speed}
        onSpeed={setSpeed}
        inMark={labelMode ? range.a : null}
        outMark={labelMode ? range.b : null}
        ranges={ranges}
        iou={iou.data}
        iouNote={iouNote}
      />
      {helpOpen && (
        <Modal title="Replay shortcuts" onClose={() => setHelpOpen(false)}>
          <table className="kv">
            <tbody>
              {[
                ['Space', 'play / pause'],
                ['Left / Right', 'previous / next frame (Shift: 10 frames)'],
                ['Home / End', 'first / last frame'],
                ['[  ]', 'slower / faster playback'],
                ['Wheel / drag', 'zoom / pan all BEV panels in sync'],
                ['Double-click / 0', 'reset zoom'],
                ['L', 'toggle labeling mode'],
                ['I / O', 'set label in / out frame (labeling mode)'],
                ['Esc / Enter / Backspace', 'cancel / close polygon / undo point'],
                ['?', 'this help'],
              ].map(([k, v]) => (
                <tr key={k}>
                  <td>
                    <Kbd>{k}</Kbd>
                  </td>
                  <td>{v}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Modal>
      )}
    </div>
  )
}
