import { Link } from 'react-router-dom'
import { Job, RegistryRow, Run, Status, useApi } from '../api'
import { Sparkline } from '../charts'
import { useRunLog } from '../components/RunCurves'
import { ago, dur, f2 } from '../lib/format'
import { Card, Empty, ErrorBox, Progress } from '../ui'

function Stat({ label, value, sub, progress, tone }: { label: string; value: React.ReactNode; sub?: React.ReactNode; progress?: number; tone?: 'accent' | 'ok' | 'warn' | 'bad' }) {
  return (
    <Card className="stat">
      <div className="stat-l">{label}</div>
      <div className="stat-v">{value}</div>
      {progress != null && <Progress value={progress} tone={tone} thin />}
      {sub && <div className="stat-s">{sub}</div>}
    </Card>
  )
}

export function RunRow({ run }: { run: Run }) {
  const { parsed } = useRunLog(run.name, 400, run.alive ? 10000 : 0)
  const p = run.progress
  const frac = p.total ? p.step / p.total : 0
  return (
    <div className="run-row">
      <div className="run-main">
        <Link to={`/pipelines?run=${encodeURIComponent(run.name)}`} className="run-name">
          {run.name}
        </Link>
        <span className={`tag ${run.alive ? 'ok' : p.status === 'done' || p.status === 'finished' ? '' : 'warn'}`}>{run.alive ? 'running' : p.status}</span>
        <span className="dim">{p.kind}</span>
      </div>
      <Progress value={frac} tone={run.alive ? 'accent' : 'ok'} thin label={`${p.step.toLocaleString()} / ${p.total.toLocaleString()}`} />
      <div className="run-meta">
        <span title="ETA">{run.alive ? `ETA ${dur(p.eta_s)}` : `elapsed ${dur(p.elapsed_s)}`}</span>
        <span title="latest loss">loss {f2(parsed.loss.y.length ? parsed.loss.y[parsed.loss.y.length - 1] : p.loss, 4)}</span>
        <span title="latest validation mIoU" className="val">
          val mIoU {f2(parsed.lastVal ?? (p.best_mIoU != null && p.best_mIoU >= 0 ? p.best_mIoU : null))}
        </span>
        <Sparkline values={parsed.loss.y} w={110} h={26} />
      </div>
    </div>
  )
}

export function bestNominal(r: RegistryRow): { mode: string; mIoU: number; ece: number; TC: number; ms: number } | null {
  const v = r.summary?.nominal ?? Object.values(r.summary ?? {})[0]
  if (!v) return null
  let best: any = null
  for (const [m, s] of Object.entries(v)) if (!best || s.mIoU > best.mIoU) best = { mode: m, ...s }
  return best
}

export default function Dashboard() {
  const status = useApi<Status>('/api/status', { poll: 5000 })
  const jobs = useApi<Job[]>('/api/jobs', { poll: 5000 })
  const runs = useApi<Run[]>('/api/runs', { poll: 5000 })
  const reg = useApi<RegistryRow[]>('/api/eval/registry', { poll: 15000 })
  const s = status.data
  const memTot = s?.mem_GB?.MemTotal ?? 0
  const memAvail = s?.mem_GB?.MemAvailable ?? 0
  const diskUsed = s ? s.disk_total_GB - s.disk_free_GB : 0
  const activeJobs = (jobs.data ?? []).filter((j) => j.alive)
  const leaderboard = [...(reg.data ?? [])]
    .map((r) => ({ r, b: bestNominal(r) }))
    .filter((x) => x.b)
    .sort((a, b) => b.b!.mIoU - a.b!.mIoU)
    .slice(0, 6)
  return (
    <div className="page">
      <h1 className="page-t">Dashboard</h1>
      {status.error && <ErrorBox msg={`Status: ${status.error}`} retry={status.reload} />}
      <div className="stats">
        <Stat label="Disk" value={s ? `${s.disk_free_GB.toFixed(0)} GB free` : '...'} progress={s ? diskUsed / s.disk_total_GB : 0} tone={s && s.disk_free_GB < 50 ? 'bad' : 'accent'} sub={s ? `${diskUsed.toFixed(0)} / ${s.disk_total_GB.toFixed(0)} GB used` : ''} />
        <Stat label="Memory" value={s ? `${memAvail.toFixed(0)} GB available` : '...'} progress={memTot ? (memTot - memAvail) / memTot : 0} tone={memTot && memAvail / memTot < 0.1 ? 'warn' : 'accent'} sub={s ? `${(memTot - memAvail).toFixed(0)} / ${memTot.toFixed(0)} GB in use - cache ${(s.mem_GB.Cached ?? 0).toFixed(0)} GB` : ''} />
        <Stat label="GPU" value={s?.gpu?.util != null ? `${s.gpu.util.toFixed(0)}% util` : s ? 'n/a' : '...'} progress={(s?.gpu?.util ?? 0) / 100} tone={s?.gpu?.util != null && s.gpu.util > 90 ? 'warn' : 'accent'} sub={s?.gpu_mhz ? `${s.gpu_mhz.toFixed(0)} MHz` : undefined} />
        <Stat label="Load average" value={s ? s.load.join('  ') : '...'} sub="1 / 5 / 15 min" />
        <Stat label="Camera frames ready" value={s ? `${s.frames_clips.toLocaleString()} / ${s.gt_clips.toLocaleString()} clips` : '...'} progress={s && s.gt_clips ? s.frames_clips / s.gt_clips : 0} tone="ok" sub={s ? `${((s.frames_clips / Math.max(1, s.gt_clips)) * 100).toFixed(1)}% of GT clips have frames` : undefined} />
      </div>
      <div className="cols2">
        <Card title="Training runs" actions={<Link to="/pipelines">Pipelines</Link>}>
          {runs.error && <ErrorBox msg={runs.error} retry={runs.reload} />}
          {runs.data && !runs.data.length && <Empty title="No training runs yet" hint="Start one from Pipelines." />}
          {(runs.data ?? []).map((r) => (
            <RunRow key={r.name} run={r} />
          ))}
        </Card>
        <Card title={`Active jobs (${activeJobs.length})`} actions={<Link to="/pipelines">Manage</Link>}>
          {jobs.error && <ErrorBox msg={jobs.error} retry={jobs.reload} />}
          {jobs.data && !activeJobs.length && <Empty title="No jobs running" hint="Training, evaluation and data jobs on thor3 show up here with progress and ETA, whether started from the UI or by a pipeline." />}
          {activeJobs.map((j) => (
            <div key={j.id} className="run-row">
              <div className="run-main">
                <b>{j.type}</b> <span className="mono dim">{j.run_dir ?? j.id}</span>
                {j.external && <span className="tag">pipeline</span>}
                <span className="dim">started {ago(j.started)}</span>
              </div>
              {j.progress ? <Progress value={j.progress.total ? j.progress.step / j.progress.total : 0} thin label={`${j.progress.step} / ${j.progress.total} - ETA ${dur(j.progress.eta_s)}`} /> : <Progress value={0} thin label="no progress file" />}
              <pre className="logtail">{(j.log_tail ?? []).slice(-3).join('\n')}</pre>
            </div>
          ))}
        </Card>
      </div>
      <Card title="Evaluation leaderboard" actions={<Link to="/evaluation">All results</Link>}>
        {reg.error && <ErrorBox msg={reg.error} retry={reg.reload} />}
        {reg.data && !leaderboard.length && <Empty title="No evaluation results yet" hint="Results appear after an eval job has finished (Pipelines -> eval)." />}
        {leaderboard.length > 0 && (
          <table className="tbl">
            <thead>
              <tr>
                <th>When</th>
                <th>Suite</th>
                <th>Solution</th>
                <th>Best mode</th>
                <th className="num">mIoU</th>
                <th className="num">ECE</th>
                <th className="num">TC</th>
                <th className="num">ms/frame</th>
              </tr>
            </thead>
            <tbody>
              {leaderboard.map(({ r, b }) => (
                <tr key={r.dir}>
                  <td>{ago(r.time)}</td>
                  <td>{r.suite}</td>
                  <td>
                    <Link to={`/evaluation?suite=${r.suite}&solution=${r.solution}`}>{r.solution}</Link>
                  </td>
                  <td>{b!.mode}</td>
                  <td className="num mono">{f2(b!.mIoU)}</td>
                  <td className="num mono">{f2(b!.ece)}</td>
                  <td className="num mono">{f2(b!.TC)}</td>
                  <td className="num mono">{f2(b!.ms, 1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Card>
    </div>
  )
}
