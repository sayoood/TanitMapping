import { useEffect, useMemo, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { jsend, Job, PredSource, Run, useApi } from '../api'
import { ClipPicker } from '../components/ClipPicker'
import { RunCharts } from '../components/RunCurves'
import { ago, dur } from '../lib/format'
import { useApp } from '../state'
import { Card, Empty, ErrorBox, Modal, Progress } from '../ui'

type Field =
  | { k: string; label: string; t: 'int'; def: number; min: number; max: number; opt?: boolean; help?: string }
  | { k: string; label: string; t: 'name'; def: string; opt?: boolean; help?: string }
  | { k: string; label: string; t: 'ckpt'; opt?: boolean; help?: string }
  | { k: string; label: string; t: 'bool'; def: boolean; help?: string }
  | { k: string; label: string; t: 'select'; options: string[]; def: string; opt?: boolean; help?: string }
  | { k: string; label: string; t: 'clip'; help?: string }
  | { k: string; label: string; t: 'src'; def: string; help?: string }

const FORMS: Record<string, Field[]> = {
  fetch_frames: [{ k: 'workers', label: 'Download workers', t: 'int', def: 6, min: 1, max: 12 }],
  train_prior: [
    { k: 'run', label: 'Run name', t: 'name', def: 'prior_v2' },
    { k: 'steps', label: 'Steps', t: 'int', def: 12000, min: 100, max: 200000 },
  ],
  train_m1: [
    { k: 'run', label: 'Run name', t: 'name', def: 'm1_v1' },
    { k: 'steps', label: 'Steps', t: 'int', def: 20000, min: 100, max: 400000 },
    { k: 'bs', label: 'Batch size', t: 'int', def: 8, min: 1, max: 32 },
    { k: 'init_bev', label: 'Init BEV decoder (prior ckpt)', t: 'ckpt', opt: true, help: 'e.g. runs/prior_v1/ckpt_best.pt' },
    { k: 'init', label: 'Init full model (ckpt)', t: 'ckpt', opt: true },
    { k: 'rig_filter', label: 'Rig filter', t: 'select', options: ['', 'A', 'B'], def: '', opt: true },
    { k: 'resume', label: 'Resume run', t: 'bool', def: false },
  ],
  train_m2: [
    { k: 'run', label: 'Run name', t: 'name', def: 'm2_v1' },
    { k: 'init', label: 'Init from Mode-1 checkpoint', t: 'ckpt' },
    { k: 'steps', label: 'Steps', t: 'int', def: 8000, min: 100, max: 200000 },
    { k: 'resume', label: 'Resume run', t: 'bool', def: false },
  ],
  eval: [
    { k: 'suite', label: 'Suite', t: 'select', options: [], def: 'quick' },
    { k: 'ckpt', label: 'Checkpoint', t: 'ckpt' },
    { k: 'name', label: 'Result name (optional)', t: 'name', def: '', opt: true },
    { k: 'max_clips', label: 'Max clips (optional)', t: 'int', def: 0, min: 0, max: 1000, opt: true, help: '0 = all clips of the suite' },
  ],
  bench_latency: [{ k: 'ckpt', label: 'Checkpoint', t: 'ckpt' }],
  render_video: [
    { k: 'clip', label: 'Clip', t: 'clip' },
    { k: 'src', label: 'Prediction source', t: 'src', def: 'core' },
  ],
}

function JobForm({ type, desc, ckpts, sources, suites, onLaunch, initial }: { type: string; desc: string; ckpts: string[]; sources: PredSource[]; suites: string[]; onLaunch: (type: string, args: Record<string, any>) => void; initial?: Record<string, any> }) {
  const fields = (FORMS[type] ?? []).map((f) => (f.k === 'suite' && f.t === 'select' ? { ...f, options: suites } : f))
  const [vals, setVals] = useState<Record<string, any>>(() => Object.fromEntries(fields.map((f) => [f.k, (initial && initial[f.k]) ?? ('def' in f ? f.def : '')])))
  useEffect(() => {
    if (initial) setVals((v) => ({ ...v, ...initial }))
  }, [initial])
  const args = () => {
    const a: Record<string, any> = {}
    for (const f of fields) {
      const v = vals[f.k]
      if (f.t === 'bool') {
        if (v) a[f.k] = true
      } else if (f.t === 'int') {
        if (!(f.opt && (!v || +v === 0))) a[f.k] = +v
      } else if (v !== '' && v != null) a[f.k] = v
    }
    return a
  }
  const missing = fields.filter((f) => !('opt' in f && f.opt) && f.t !== 'bool' && f.t !== 'int' && !vals[f.k] && !(f.t === 'select')).map((f) => f.label)
  return (
    <Card title={type} className="jobform">
      <div className="dim" style={{ marginBottom: 8 }}>
        {desc}
      </div>
      <div className="form">
        {fields.map((f) => (
          <label className="fld" key={f.k}>
            <span>
              {f.label}
              {'opt' in f && f.opt ? <em className="dim"> optional</em> : null}
            </span>
            {f.t === 'int' && <input className="inp" type="number" min={f.min} max={f.max} value={vals[f.k]} onChange={(e) => setVals({ ...vals, [f.k]: e.target.value })} />}
            {f.t === 'name' && <input className="inp mono" value={vals[f.k]} onChange={(e) => setVals({ ...vals, [f.k]: e.target.value })} spellCheck={false} />}
            {f.t === 'ckpt' && (
              <>
                <input className="inp mono" list={`ck-${type}-${f.k}`} value={vals[f.k] ?? ''} placeholder={ckpts.length ? 'select or type runs/<run>/ckpt_best.pt' : 'no checkpoints yet'} onChange={(e) => setVals({ ...vals, [f.k]: e.target.value })} spellCheck={false} />
                <datalist id={`ck-${type}-${f.k}`}>
                  {ckpts.map((c) => (
                    <option key={c} value={c} />
                  ))}
                </datalist>
              </>
            )}
            {f.t === 'bool' && (
              <span className="chk">
                <input type="checkbox" checked={!!vals[f.k]} onChange={(e) => setVals({ ...vals, [f.k]: e.target.checked })} /> enabled
              </span>
            )}
            {f.t === 'select' && (
              <select className="inp" value={vals[f.k]} onChange={(e) => setVals({ ...vals, [f.k]: e.target.value })}>
                {f.options.map((o) => (
                  <option key={o} value={o}>
                    {o || 'any'}
                  </option>
                ))}
              </select>
            )}
            {f.t === 'clip' && <ClipPicker value={vals[f.k] || null} onChange={(s) => setVals({ ...vals, [f.k]: s })} width={260} />}
            {f.t === 'src' && (
              <>
                <input className="inp mono" list="srcs" value={vals[f.k]} onChange={(e) => setVals({ ...vals, [f.k]: e.target.value })} />
                <datalist id="srcs">
                  {sources.map((s) => (
                    <option key={s.id} value={s.id} />
                  ))}
                </datalist>
              </>
            )}
            {f.help && <small className="dim">{f.help}</small>}
          </label>
        ))}
      </div>
      <div className="row-btns">
        <button className="btn primary" disabled={missing.length > 0} title={missing.length ? `Required: ${missing.join(', ')}` : ''} onClick={() => onLaunch(type, args())}>
          Launch...
        </button>
      </div>
    </Card>
  )
}

function JobCard({ j, onStop }: { j: Job; onStop: (j: Job) => void }) {
  const [open, setOpen] = useState(j.alive)
  const p = j.progress
  return (
    <div className={`job ${j.alive ? 'alive' : ''}`}>
      <div className="job-h">
        <b>{j.type}</b>
        <span className="mono dim">{j.id}</span>
        <span className={`tag ${j.alive ? 'ok' : j.stopped ? 'warn' : ''}`}>{j.alive ? 'running' : j.stopped ? 'stopped' : 'finished'}</span>
        {j.external && <span className="tag" title="started by a pipeline script or a shell on thor3">pipeline</span>}
        <span className="dim">started {ago(j.started)}</span>
        <span className="grow" />
        <button className="btn sm ghost" onClick={() => setOpen(!open)}>
          {open ? 'hide log' : 'show log'}
        </button>
        {j.alive && !j.external && (
          <button className="btn sm danger" onClick={() => onStop(j)}>
            Stop
          </button>
        )}
      </div>
      <div className="job-args">
        {Object.entries(j.args ?? {}).map(([k, v]) => (
          <span key={k} className="tag">
            {k}: {String(v)}
          </span>
        ))}
      </div>
      {p && <Progress value={p.total ? p.step / p.total : 0} thin label={`${p.step.toLocaleString()} / ${p.total.toLocaleString()} - ${p.status} - ETA ${dur(p.eta_s)}${p.loss != null ? ` - loss ${p.loss.toFixed(4)}` : ''}`} />}
      {open && <pre className="logtail">{(j.log_tail ?? []).join('\n') || '(no output yet)'}</pre>}
    </div>
  )
}

export default function Pipelines() {
  const { meta, toast } = useApp()
  const [sp, setSp] = useSearchParams()
  const jobs = useApi<Job[]>('/api/jobs', { poll: 3000 })
  const runs = useApi<Run[]>('/api/runs', { poll: 5000 })
  const ckpts = useApi<string[]>('/api/checkpoints')
  const sources = useApi<PredSource[]>('/api/pred_sources')
  const [confirm, setConfirm] = useState<{ type: string; args: Record<string, any> } | null>(null)
  const [stop, setStop] = useState<Job | null>(null)
  const [busy, setBusy] = useState(false)
  const [showAll, setShowAll] = useState(false)
  const runSel = sp.get('run')
  const types = useMemo(() => Object.keys(meta?.job_types ?? {}), [meta])
  const run = (runs.data ?? []).find((r) => r.name === runSel)
  const launch = async () => {
    if (!confirm) return
    setBusy(true)
    try {
      const r = await jsend<Job>('POST', '/api/jobs', confirm)
      toast(`Started ${r.id}`, 'ok')
      setConfirm(null)
      jobs.reload()
    } catch (e: any) {
      toast(`Launch failed: ${e.message}`, 'err')
    } finally {
      setBusy(false)
    }
  }
  const doStop = async () => {
    if (!stop) return
    try {
      await jsend('POST', `/api/jobs/${stop.id}/stop`)
      toast(`Stop signal sent to ${stop.id}`, 'ok')
    } catch (e: any) {
      toast(`Stop failed: ${e.message}`, 'err')
    }
    setStop(null)
    jobs.reload()
  }
  const jl = jobs.data ?? []
  const shown = showAll ? jl : jl.slice(0, 8)
  return (
    <div className="page">
      <h1 className="page-t">Pipelines</h1>
      <div className="cols2 wide-left">
        <div>
          <Card title={`Jobs (${jl.filter((j) => j.alive).length} running)`} actions={<span className="dim">refreshes every 3 s</span>}>
            {jobs.error && <ErrorBox msg={jobs.error} retry={jobs.reload} />}
            {jobs.data && !jl.length && <Empty title="No jobs launched yet" hint="Use the forms below to start a pipeline step. Jobs run detached on thor3." />}
            {shown.map((j) => (
              <JobCard key={j.id} j={j} onStop={setStop} />
            ))}
            {jl.length > 8 && (
              <button className="btn sm" onClick={() => setShowAll(!showAll)}>
                {showAll ? 'show recent only' : `show all ${jl.length}`}
              </button>
            )}
          </Card>
          <Card title="Training runs" className="mt">
            {runs.error && <ErrorBox msg={runs.error} retry={runs.reload} />}
            {runs.data && !runs.data.length && <Empty title="No runs" />}
            {(runs.data ?? []).map((r) => {
              const p = r.progress
              return (
                <div key={r.name} className={`run-row clickable ${runSel === r.name ? 'sel' : ''}`} onClick={() => setSp({ run: r.name })}>
                  <div className="run-main">
                    <b>{r.name}</b>
                    <span className={`tag ${r.alive ? 'ok' : ''}`}>{r.alive ? 'running' : p.status}</span>
                    <span className="dim">{p.kind}</span>
                    <span className="grow" />
                    <span className="dim">{r.checkpoints.length} checkpoint(s)</span>
                  </div>
                  <Progress value={p.total ? p.step / p.total : 0} thin label={`${p.step.toLocaleString()} / ${p.total.toLocaleString()} - ETA ${dur(p.eta_s)}`} />
                </div>
              )
            })}
          </Card>
          {run && (
            <Card title={`Curves: ${run.name}`} className="mt" actions={<button className="btn sm ghost" onClick={() => setSp({})}>close</button>}>
              <RunCharts name={run.name} />
              {run.checkpoints.length > 0 && (
                <div className="hint">
                  Checkpoints: {run.checkpoints.map((c) => <code key={c}>{c} </code>)}
                </div>
              )}
              <details>
                <summary className="dim">config</summary>
                <pre className="logtail">{JSON.stringify(run.config, null, 2)}</pre>
              </details>
            </Card>
          )}
        </div>
        <div className="forms">
          {meta ? types.map((t) => <JobForm key={t} type={t} desc={meta.job_types[t]} ckpts={ckpts.data ?? []} sources={sources.data ?? []} suites={meta.suites} onLaunch={(ty, args) => setConfirm({ type: ty, args })} />) : <Empty title="Loading job types..." />}
        </div>
      </div>
      {confirm && (
        <Modal title={`Launch ${confirm.type}?`} onClose={() => setConfirm(null)}>
          <p className="dim">This starts a detached process on the compute host (thor3). GPU time is shared with running jobs.</p>
          <pre className="logtail">{JSON.stringify(confirm.args, null, 2)}</pre>
          <div className="row-btns">
            <button className="btn primary" onClick={launch} disabled={busy}>
              {busy ? 'Starting...' : 'Launch'}
            </button>
            <button className="btn" onClick={() => setConfirm(null)}>
              Cancel
            </button>
          </div>
        </Modal>
      )}
      {stop && (
        <Modal title={`Stop ${stop.id}?`} onClose={() => setStop(null)}>
          <p>The process group receives SIGTERM. Training can be resumed from its last checkpoint with the resume option.</p>
          <div className="row-btns">
            <button className="btn danger" onClick={doStop}>
              Stop job
            </button>
            <button className="btn" onClick={() => setStop(null)}>
              Cancel
            </button>
          </div>
        </Modal>
      )}
    </div>
  )
}
