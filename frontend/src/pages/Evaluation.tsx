import { useMemo, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { EvalResult, jsend, ModeResult, RegistryRow, useApi, Job } from '../api'
import { Bars, ColumnChart, LineChart, Reliability, SERIES_COLORS } from '../charts'
import { ago, f2, pct, when } from '../lib/format'
import { useApp } from '../state'
import { Card, Empty, ErrorBox, Loading, Modal, Seg } from '../ui'

export function KV({ rows }: { rows: [string, React.ReactNode][] }) {
  return (
    <table className="kv">
      <tbody>
        {rows.map(([k, v]) => (
          <tr key={k}>
            <td>{k}</td>
            <td className="mono">{v}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function Kpi({ label, value, sub }: { label: string; value: React.ReactNode; sub?: string }) {
  return (
    <div className="kpi">
      <div className="kpi-l">{label}</div>
      <div className="kpi-v mono">{value}</div>
      {sub && <div className="kpi-s">{sub}</div>}
    </div>
  )
}

export function GenericTable({ rows }: { rows: Record<string, any>[] }) {
  const cols = useMemo(() => {
    const s = new Set<string>()
    rows.forEach((r) => Object.entries(r).forEach(([k, v]) => (v == null || typeof v !== 'object') && s.add(k)))
    return [...s]
  }, [rows])
  const fmt = (v: any) => (typeof v === 'number' ? (Number.isInteger(v) ? String(v) : v.toFixed(3)) : v == null ? '-' : String(v))
  return (
    <div className="tbl-wrap">
      <table className="tbl">
        <thead>
          <tr>
            {cols.map((c) => (
              <th key={c}>{c}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {cols.map((c) => (
                <td key={c} className="mono">
                  {fmt(r[c])}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/** Flatten /api/latency records ({name, device, image, results: {nCams: {variant: {p50_ms, ...}}}}) into table rows. */
function latencyRows(recs: Record<string, any>[]): Record<string, any>[] {
  const out: Record<string, any>[] = []
  for (const r of recs) {
    const res = r.results
    if (!res || typeof res !== 'object') {
      out.push(r)
      continue
    }
    for (const [n, cams] of Object.entries<any>(res)) {
      for (const [variant, v] of Object.entries<any>(cams)) {
        if (!v || typeof v !== 'object' || Array.isArray(v)) continue
        out.push({ run: r.name, device: r.device, image: Array.isArray(r.image) ? r.image.join('x') : r.image, cameras: +n, variant, p50_ms: v.p50_ms, p95_ms: v.p95_ms, mean_ms: v.mean_ms, peak_GB: v.peak_GB, argmax_agreement: v.argmax_agreement, engine_MB: v.engine_MB })
      }
    }
  }
  return out
}

function rangeMid(k: string): number {
  const m = k.match(/(\d+)-(\d+)/)
  return m ? (+m[1] + +m[2]) / 2 : 0
}

function ResultDetail({ suite, solution }: { suite: string; solution: string }) {
  const { meta } = useApp()
  const { data, error, loading, reload } = useApi<EvalResult>(`/api/eval/result?suite=${encodeURIComponent(suite)}&solution=${encodeURIComponent(solution)}`)
  const [variant, setVariant] = useState<string>('nominal')
  const [mode, setMode] = useState<string>('')
  const [rangeClasses, setRangeClasses] = useState(false)
  if (error) return <ErrorBox msg={`Result: ${error}`} retry={reload} />
  if (loading && !data) return <Loading label="Loading result" />
  if (!data) return null
  const variants = Object.keys(data.variants ?? {})
  const v = data.variants[variants.includes(variant) ? variant : variants[0]]
  const modes = Object.keys(v?.modes ?? {})
  const m: ModeResult | undefined = v?.modes?.[modes.includes(mode) ? mode : modes[0]]
  const mName = modes.includes(mode) ? mode : modes[0]
  const classes = meta?.classes ?? Object.keys(m?.iou ?? {})
  const nominal = data.variants.nominal
  const retention = variants.length > 1 && nominal ? variants.map((vn) => ({ label: vn, value: nominal.modes[mName]?.mIoU ? (data.variants[vn].modes[mName]?.mIoU ?? NaN) / nominal.modes[mName].mIoU : null })) : null
  const rangeKeys = Object.keys(m?.by_range ?? {}).sort((a, b) => rangeMid(a) - rangeMid(b))
  const ego = m?.ego_motion
  return (
    <>
      <Card
        title={
          <>
            {suite} / {solution}
          </>
        }
        actions={
          <>
            {variants.length > 1 && (
              <select className="inp sm" value={variants.includes(variant) ? variant : variants[0]} onChange={(e) => setVariant(e.target.value)}>
                {variants.map((x) => (
                  <option key={x}>{x}</option>
                ))}
              </select>
            )}
            <Seg small value={mName ?? ''} onChange={setMode} options={modes.map((x) => ({ value: x, label: x }))} />
          </>
        }
      >
        <div className="dim mono" style={{ marginBottom: 8 }}>
          ckpt {data.ckpt} - {data.clips ?? '?'} clips{data.wall_s ? ` - ${(data.wall_s / 60).toFixed(1)} min wall` : ''}
        </div>
        {m ? (
          <div className="kpis">
            <Kpi label="mIoU" value={f2(m.mIoU)} sub="classes 1-7" />
            <Kpi label="mIoU (all 8)" value={f2(m.mIoU_all8)} />
            <Kpi label="Pixel acc." value={pct(m.pixel_acc)} />
            <Kpi label="ECE" value={f2(m.ece)} sub="lower is better" />
            <Kpi label="NLL" value={f2(m.nll)} />
            <Kpi label="Brier" value={f2(m.brier)} />
            <Kpi label="Imagination mIoU" value={f2(m.imagination?.mIoU)} sub="unobserved cells" />
            <Kpi label="Temporal consistency" value={f2(m.temporal?.TC)} />
            <Kpi label="ms / frame" value={f2(m.time_per_frame_ms, 1)} />
            <Kpi label="Frames / cells" value={`${m.frames ?? '-'} / ${m.cells ? (m.cells / 1e6).toFixed(0) + 'M' : '-'}`} />
          </div>
        ) : (
          <Empty title="No mode results in this variant" />
        )}
      </Card>
      {m && (
        <>
          <div className="cols2">
            <Card title="Per-class IoU">
              <Bars labelW={130} items={classes.map((c, i) => ({ label: `${i} ${c}`, value: m.iou?.[c] }))} />
              <table className="tbl compact" style={{ marginTop: 10 }}>
                <thead>
                  <tr>
                    <th>Class</th>
                    <th className="num">Precision</th>
                    <th className="num">Recall</th>
                    <th className="num">F1</th>
                    <th className="num">GT share</th>
                  </tr>
                </thead>
                <tbody>
                  {classes.map((c) => (
                    <tr key={c}>
                      <td>{c}</td>
                      <td className="num mono">{f2(m.precision?.[c])}</td>
                      <td className="num mono">{f2(m.recall?.[c])}</td>
                      <td className="num mono">{f2(m.f1?.[c])}</td>
                      <td className="num mono">{pct(m.gt_share?.[c])}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Card>
            <Card
              title="Quality by range ahead"
              actions={
                <label className="chk">
                  <input type="checkbox" checked={rangeClasses} onChange={(e) => setRangeClasses(e.target.checked)} /> per class
                </label>
              }
            >
              {rangeKeys.length ? (
                <LineChart
                  height={260}
                  yMin={0}
                  yMax={1}
                  xLabel="distance ahead (m)"
                  yLabel="IoU"
                  xFmt={(x) => String(x)}
                  series={[
                    { name: 'mIoU', color: '#e6e9ef', x: rangeKeys.map(rangeMid), y: rangeKeys.map((k) => m.by_range[k].mIoU) },
                    ...(rangeClasses ? classes.slice(1).map((c, i) => ({ name: c, color: SERIES_COLORS[i % SERIES_COLORS.length], x: rangeKeys.map(rangeMid), y: rangeKeys.map((k) => m.by_range[k].iou?.[c] ?? null) })) : []),
                  ]}
                />
              ) : (
                <Empty title="No range breakdown" />
              )}
              <div className="dim">Bands: {rangeKeys.join(', ')}</div>
            </Card>
          </div>
          <div className="cols3">
            <Card title="Reliability diagram">
              {m.reliability?.conf?.length ? <Reliability {...m.reliability} /> : <Empty title="n/a" />}
              <div className="dim">ECE {f2(m.ece)} - dashed line = perfect calibration, bars = cell counts per bin</div>
            </Card>
            <Card title="Temporal / imagination">
              <KV
                rows={[
                  ['Temporal consistency TC', f2(m.temporal?.TC)],
                  ['TC mIoU', f2(m.temporal?.TC_mIoU)],
                  ['GT temporal (reference)', f2((v?.gt_temporal as any)?.TC)],
                  ['Imagination mIoU', f2(m.imagination?.mIoU)],
                  ['Imagination cells', m.imagination?.cells != null ? `${(m.imagination.cells / 1e6).toFixed(1)}M` : '-'],
                ]}
              />
            </Card>
            <Card title="Ego-motion">
              {ego ? (
                <table className="tbl compact">
                  <thead>
                    <tr>
                      <th>Metric</th>
                      <th className="num">Raw</th>
                      <th className="num">Corrected</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[
                      ['Translation err (m)', 'raw_t_mean', 'cor_t_mean'],
                      ['Rotation err (rad)', 'raw_r_mean', 'cor_r_mean'],
                      ['ATE (m)', 'ate_raw_mean', 'ate_cor_mean'],
                      ['Translation p95', 'raw_t_p95', 'cor_t_p95'],
                      ['Rotation p95', 'raw_r_p95', 'cor_r_p95'],
                      ['ATE p95', 'ate_raw_p95', 'ate_cor_p95'],
                    ]
                      .filter(([, a, b]) => ego[a] != null || ego[b] != null)
                      .map(([l, a, b]) => (
                        <tr key={l}>
                          <td>{l}</td>
                          <td className="num mono">{f2(ego[a], 4)}</td>
                          <td className="num mono">{f2(ego[b], 4)}</td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              ) : (
                <Empty title="Not applicable" hint="Ego-motion errors exist for the temporal modes (M2 / M3) only." />
              )}
            </Card>
          </div>
        </>
      )}
      {retention && (
        <Card title={`Agnosticism: ${mName} mIoU retention vs nominal`}>
          <ColumnChart items={retention} ref100={1} />
          <div className="dim">Each bar = variant mIoU / nominal mIoU (dashed line = 100 %). A camera-agnostic model keeps bars close to the line when intrinsics, mounting or resolution change.</div>
          <table className="tbl compact" style={{ marginTop: 8 }}>
            <thead>
              <tr>
                <th>Variant</th>
                {modes.map((x) => (
                  <th key={x} className="num">
                    {x} mIoU
                  </th>
                ))}
                <th className="num">Retention ({mName})</th>
              </tr>
            </thead>
            <tbody>
              {variants.map((vn, i) => (
                <tr key={vn}>
                  <td>{vn}</td>
                  {modes.map((x) => (
                    <td key={x} className="num mono">
                      {f2(data.variants[vn].modes[x]?.mIoU)}
                    </td>
                  ))}
                  <td className="num mono">{pct(retention[i].value)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      )}
      {v?.per_clip && v.per_clip.length > 0 && (
        <Card title={`Per-clip results (${mName}, worst first)`}>
          <div className="tbl-wrap" style={{ maxHeight: 320 }}>
            <table className="tbl hov compact">
              <thead>
                <tr>
                  <th>Clip</th>
                  <th>Rig</th>
                  <th className="num">Frames</th>
                  <th className="num">mIoU</th>
                </tr>
              </thead>
              <tbody>
                {[...v.per_clip]
                  .sort((a, b) => (a[mName]?.mIoU ?? 9) - (b[mName]?.mIoU ?? 9))
                  .slice(0, 80)
                  .map((r) => (
                    <tr key={r.sha12}>
                      <td>
                        <Link className="mono" to={`/replay/${r.sha12}`}>
                          {r.sha12}
                        </Link>
                      </td>
                      <td>{r.rig}</td>
                      <td className="num mono">{r.frames}</td>
                      <td className="num mono">{f2(r[mName]?.mIoU)}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </>
  )
}

export default function Evaluation() {
  const { meta, toast } = useApp()
  const [sp, setSp] = useSearchParams()
  const reg = useApi<RegistryRow[]>('/api/eval/registry', { poll: 20000 })
  const lat = useApi<Record<string, any>[]>('/api/latency')
  const ckpts = useApi<string[]>('/api/checkpoints')
  const suiteF = sp.get('f') ?? ''
  const suite = sp.get('suite')
  const solution = sp.get('solution')
  const [launch, setLaunch] = useState(false)
  const [form, setForm] = useState({ suite: 'quick', ckpt: '', name: '', max_clips: '' })
  const rows = useMemo(() => [...(reg.data ?? [])].filter((r) => !suiteF || r.suite === suiteF).sort((a, b) => b.time - a.time), [reg.data, suiteF])
  const doLaunch = async () => {
    const args: Record<string, any> = { suite: form.suite, ckpt: form.ckpt }
    if (form.name) args.name = form.name
    if (form.max_clips) args.max_clips = +form.max_clips
    try {
      const j = await jsend<Job>('POST', '/api/jobs', { type: 'eval', args })
      toast(`Eval job ${j.id} started`, 'ok')
      setLaunch(false)
    } catch (e: any) {
      toast(`Launch failed: ${e.message}`, 'err')
    }
  }
  const modeCells = (r: RegistryRow) => {
    const v = r.summary?.nominal ?? Object.values(r.summary ?? {})[0] ?? {}
    return Object.entries(v).map(([m, s]) => (
      <span key={m} className="tag" title={`ECE ${f2(s.ece)}  TC ${f2(s.TC)}  ${f2(s.ms, 1)} ms`}>
        {m} {f2(s.mIoU)}
      </span>
    ))
  }
  return (
    <div className="page">
      <h1 className="page-t">Evaluation</h1>
      <Card
        title={`Registry (${rows.length})`}
        actions={
          <>
            <select className="inp sm" value={suiteF} onChange={(e) => setSp((p) => { const n = new URLSearchParams(p); if (e.target.value) n.set('f', e.target.value); else n.delete('f'); return n })}>
              <option value="">all suites</option>
              {(meta?.suites ?? []).map((s) => (
                <option key={s}>{s}</option>
              ))}
            </select>
            <button className="btn sm primary" onClick={() => setLaunch(true)}>
              Run evaluation...
            </button>
          </>
        }
      >
        {reg.error && <ErrorBox msg={reg.error} retry={reg.reload} />}
        {reg.data && !rows.length && <Empty title="No evaluation results yet" hint="Once a Mode-1 checkpoint exists, launch an eval job (button above or Pipelines). Finished runs are listed here with their nominal-variant mIoU per mode." />}
        {rows.length > 0 && (
          <div className="tbl-wrap">
            <table className="tbl hov">
              <thead>
                <tr>
                  <th>When</th>
                  <th>Suite</th>
                  <th>Solution</th>
                  <th>Checkpoint</th>
                  <th>mIoU per mode (nominal)</th>
                  <th className="num">Variants</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.dir} className={`click ${r.suite === suite && r.solution === solution ? 'sel' : ''}`} onClick={() => setSp((p) => { const n = new URLSearchParams(p); n.set('suite', r.suite); n.set('solution', r.solution); return n })}>
                    <td title={when(r.time)}>{ago(r.time)}</td>
                    <td>{r.suite}</td>
                    <td className="mono">{r.solution}</td>
                    <td className="mono dim">{r.ckpt}</td>
                    <td>{modeCells(r)}</td>
                    <td className="num">{Object.keys(r.summary ?? {}).length}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
      {suite && solution && <ResultDetail suite={suite} solution={solution} />}
      <Card title="Deploy latency benchmark">
        {lat.error && <ErrorBox msg={lat.error} retry={lat.reload} />}
        {lat.data && !lat.data.length && <Empty title="No latency benchmark yet" hint="Run bench_latency from Pipelines (eager / compiled / TensorRT for 1, 3 and 7 cameras)." />}
        {lat.data && lat.data.length > 0 && <GenericTable rows={latencyRows(lat.data)} />}
      </Card>
      {launch && (
        <Modal title="Run an evaluation" onClose={() => setLaunch(false)}>
          <div className="form">
            <label className="fld">
              <span>Suite</span>
              <select className="inp" value={form.suite} onChange={(e) => setForm({ ...form, suite: e.target.value })}>
                {(meta?.suites ?? []).map((s) => (
                  <option key={s}>{s}</option>
                ))}
              </select>
            </label>
            <label className="fld">
              <span>Checkpoint</span>
              <input className="inp mono" list="ev-ck" value={form.ckpt} onChange={(e) => setForm({ ...form, ckpt: e.target.value })} placeholder={(ckpts.data ?? []).length ? 'select or type' : 'no checkpoints available yet'} />
              <datalist id="ev-ck">
                {(ckpts.data ?? []).map((c) => (
                  <option key={c} value={c} />
                ))}
              </datalist>
            </label>
            <label className="fld">
              <span>Name (optional)</span>
              <input className="inp mono" value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} />
            </label>
            <label className="fld">
              <span>Max clips (optional)</span>
              <input className="inp" type="number" min={1} value={form.max_clips} onChange={(e) => setForm({ ...form, max_clips: e.target.value })} />
            </label>
          </div>
          <div className="row-btns">
            <button className="btn primary" disabled={!form.ckpt} onClick={doLaunch}>
              Launch eval job
            </button>
            <button className="btn" onClick={() => setLaunch(false)}>
              Cancel
            </button>
          </div>
        </Modal>
      )}
    </div>
  )
}
