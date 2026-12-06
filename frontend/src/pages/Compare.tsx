import { useEffect, useMemo, useRef, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { EvalResult, frameUrl, PredSource, predUrl, RegistryRow, useApi } from '../api'
import { Bars, Radar } from '../charts'
import { ClipPicker, useClips } from '../components/ClipPicker'
import { PanelCell } from '../components/PanelCell'
import { f2 } from '../lib/format'
import { classIoU, loadCodes } from '../lib/raster'
import { ViewSync } from '../lib/view'
import { useApp } from '../state'
import { Card, Empty, ErrorBox, Loading, useHotkeys } from '../ui'

const MC: Record<string, string> = { m1: '#4f8cff', m2: '#f5a524', m3: '#3ecf8e' }
const MODE_NAME: Record<string, string> = { m1: 'Mode 1', m2: 'Mode 2', m3: 'Mode 3' }

function useResult(id: string | null) {
  const [suite, solution] = id ? id.split('/') : [null, null]
  return useApi<EvalResult>(suite && solution ? `/api/eval/result?suite=${encodeURIComponent(suite)}&solution=${encodeURIComponent(solution)}` : null)
}

function SourcePick({ label, src, mode, onSrc, onMode, sources, modes }: { label: string; src: string | null; mode: string; onSrc: (s: string) => void; onMode: (m: string) => void; sources: PredSource[]; modes: string[] }) {
  return (
    <label className="tb-f">
      <span>{label}</span>
      <select className="inp sm" value={src ?? ''} onChange={(e) => onSrc(e.target.value)}>
        <option value="">-</option>
        {sources.map((s) => (
          <option key={s.id}>{s.id}</option>
        ))}
      </select>
      <select className="inp sm" value={mode} onChange={(e) => onMode(e.target.value)}>
        {modes.map((m) => (
          <option key={m}>{m}</option>
        ))}
      </select>
    </label>
  )
}

function Scorecard() {
  const reg = useApi<RegistryRow[]>('/api/eval/registry')
  const rows = useMemo(() => [...(reg.data ?? [])].sort((a, b) => b.time - a.time), [reg.data])
  const [pick, setPick] = useState<Record<string, string>>({})
  const modes = ['m1', 'm2', 'm3']
  const defaultFor = (m: string) => {
    const r = rows.find((x) => Object.values(x.summary ?? {}).some((v) => v[m]))
    return r ? `${r.suite}/${r.solution}` : ''
  }
  const sel = (m: string) => pick[m] ?? defaultFor(m)
  const r1 = useResult(sel('m1') || null)
  const r2 = useResult(sel('m2') || null)
  const r3 = useResult(sel('m3') || null)
  const res: Record<string, EvalResult | undefined> = { m1: r1.data, m2: r2.data, m3: r3.data }
  const get = (m: string) => {
    const r = res[m]
    const v = r?.variants?.nominal ?? Object.values(r?.variants ?? {})[0]
    return v?.modes?.[m]
  }
  const metrics: { key: string; label: string; better: 'high' | 'low'; val: (m: string) => number | null | undefined; fmt?: (v: number) => string }[] = [
    { key: 'q', label: 'Quality mIoU', better: 'high', val: (m) => get(m)?.mIoU },
    { key: 'img', label: 'Imagination mIoU', better: 'high', val: (m) => get(m)?.imagination?.mIoU },
    { key: 'tc', label: 'Temporal consistency TC', better: 'high', val: (m) => get(m)?.temporal?.TC },
    { key: 'et', label: 'Ego-motion translation err (m, corrected)', better: 'low', val: (m) => get(m)?.ego_motion?.cor_t_mean },
    { key: 'er', label: 'Ego-motion rotation err (rad, corrected)', better: 'low', val: (m) => get(m)?.ego_motion?.cor_r_mean },
    { key: 'ate', label: 'ATE (m, corrected)', better: 'low', val: (m) => get(m)?.ego_motion?.ate_cor_mean },
    { key: 'ece', label: 'ECE', better: 'low', val: (m) => get(m)?.ece },
    { key: 'ms', label: 'ms / frame', better: 'low', val: (m) => get(m)?.time_per_frame_ms },
  ]
  const present = modes.filter((m) => get(m))
  const best = (mt: (typeof metrics)[number]) => {
    const vals = present.map((m) => [m, mt.val(m)] as const).filter((x): x is readonly [string, number] => x[1] != null && Number.isFinite(x[1]))
    if (vals.length < 2) return null
    return vals.reduce((a, b) => ((mt.better === 'high' ? b[1] > a[1] : b[1] < a[1]) ? b : a))[0]
  }
  // radar normalisation: 1 = best of the shown modes
  const axes = ['mIoU', 'Imagination', 'TC', 'Calibration (1-ECE)', 'Speed', 'Ego-motion']
  const norm = (m: string): (number | null)[] => {
    const hi = (k: string) => {
      const vs = present.map((x) => metrics.find((q) => q.key === k)!.val(x)).filter((x): x is number => x != null && x > 0)
      const v = metrics.find((q) => q.key === k)!.val(m)
      return v != null && vs.length ? v / Math.max(...vs) : null
    }
    const lo = (k: string) => {
      const vs = present.map((x) => metrics.find((q) => q.key === k)!.val(x)).filter((x): x is number => x != null && x > 0)
      const v = metrics.find((q) => q.key === k)!.val(m)
      return v != null && v > 0 && vs.length ? Math.min(...vs) / v : null
    }
    const ece = get(m)?.ece
    return [hi('q'), hi('img'), hi('tc'), ece != null ? 1 - ece : null, lo('ms'), lo('ate') ?? lo('et')]
  }
  if (reg.error) return <ErrorBox msg={reg.error} retry={reg.reload} />
  return (
    <Card title="Scorecard: Mode 1 vs Mode 2 vs Mode 3" actions={<span className="dim">nominal variant of each selected evaluation</span>}>
      {reg.data && !rows.length ? (
        <Empty title="No evaluation results yet" hint="The scorecard compares quality, imagination, temporal consistency, ego-motion errors, calibration and speed of the three modes as soon as evaluation runs exist (Evaluation page / Pipelines)." />
      ) : (
        <>
          <div className="filters">
            {modes.map((m) => (
              <label key={m} className="tb-f">
                <span style={{ color: MC[m] }}>{MODE_NAME[m]} from</span>
                <select className="inp sm" value={sel(m)} onChange={(e) => setPick({ ...pick, [m]: e.target.value })}>
                  <option value="">-</option>
                  {rows
                    .filter((r) => Object.values(r.summary ?? {}).some((v) => v[m]))
                    .map((r) => (
                      <option key={r.dir} value={`${r.suite}/${r.solution}`}>
                        {r.suite}/{r.solution}
                      </option>
                    ))}
                </select>
              </label>
            ))}
          </div>
          {(r1.loading || r2.loading || r3.loading) && !present.length && <Loading />}
          {present.length > 0 && (
            <div className="cols2">
              <div>
                <table className="tbl">
                  <thead>
                    <tr>
                      <th>Metric</th>
                      {present.map((m) => (
                        <th key={m} className="num" style={{ color: MC[m] }}>
                          {MODE_NAME[m]}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {metrics.map((mt) => {
                      const b = best(mt)
                      return (
                        <tr key={mt.key}>
                          <td>
                            {mt.label} <span className="dim">{mt.better === 'high' ? '\u2191' : '\u2193'}</span>
                          </td>
                          {present.map((m) => (
                            <td key={m} className={`num mono ${b === m ? 'best' : ''}`}>
                              {f2(mt.val(m), mt.key === 'ms' ? 1 : 4)}
                            </td>
                          ))}
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
                <div style={{ marginTop: 12 }}>
                  {['q', 'img', 'tc'].map((k) => {
                    const mt = metrics.find((x) => x.key === k)!
                    return (
                      <div key={k} style={{ marginBottom: 8 }}>
                        <div className="sub-h">{mt.label}</div>
                        <Bars labelW={70} items={present.map((m) => ({ label: MODE_NAME[m], value: mt.val(m), color: MC[m] }))} />
                      </div>
                    )
                  })}
                </div>
              </div>
              <div>
                <Radar axes={axes} size={330} series={present.map((m) => ({ name: MODE_NAME[m], color: MC[m], values: norm(m) }))} />
                <div className="legend-row" style={{ justifyContent: 'center' }}>
                  {present.map((m) => (
                    <span key={m}>
                      <i style={{ background: MC[m] }} /> {MODE_NAME[m]}
                    </span>
                  ))}
                </div>
                <div className="dim" style={{ textAlign: 'center', marginTop: 6 }}>
                  Radar axes are normalised so 1 = best of the shown modes (speed and ego-motion: inverse of ms / error).
                </div>
              </div>
            </div>
          )}
          {!present.length && !r1.loading && <Empty title="Selected evaluations contain no mode data" />}
        </>
      )}
    </Card>
  )
}

export default function Compare() {
  const [sp, setSp] = useSearchParams()
  const { meta } = useApp()
  const sources = useApi<PredSource[]>('/api/pred_sources')
  const clips = useClips('eval')
  const src = sources.data ?? []
  const sha = sp.get('sha') ?? src.find((s) => s.clips.length)?.clips[0] ?? clips.data?.[0]?.sha12 ?? null
  const clipInfo = (clips.data ?? []).find((c) => c.sha12 === sha)
  const T = clipInfo?.T ?? 200
  const t = Math.min(T - 1, Math.max(0, parseInt(sp.get('t') ?? '0') || 0))
  const a = sp.get('a') ?? src[0]?.id ?? null
  const b = sp.get('b') ?? src[0]?.id ?? null
  const modesOf = (id: string | null) => src.find((s) => s.id === id)?.modes ?? ['m1', 'm2', 'm3']
  const am = sp.get('am') ?? modesOf(a)[0] ?? 'm1'
  const bm = sp.get('bm') ?? modesOf(b)[1] ?? modesOf(b)[0] ?? 'm2'
  const set = (k: string, v: string | null) => setSp((p) => { const n = new URLSearchParams(p); if (v == null) n.delete(k); else n.set(k, v); return n }, { replace: true })
  const sync = useRef(new ViewSync()).current
  useHotkeys((e) => {
    if (e.key === 'ArrowLeft') return set('t', String(Math.max(0, t - (e.shiftKey ? 10 : 1)))), true
    if (e.key === 'ArrowRight') return set('t', String(Math.min(T - 1, t + (e.shiftKey ? 10 : 1)))), true
    if (e.key === '0') return sync.reset(), true
  }, [t, T])

  // per-class IoU on this frame
  const [frameIou, setFrameIou] = useState<{ a: (number | null)[]; b: (number | null)[]; ma: number | null; mb: number | null } | null>(null)
  const [fiErr, setFiErr] = useState<string | null>(null)
  useEffect(() => {
    setFrameIou(null)
    setFiErr(null)
    if (!sha || !a || !b) return
    let dead = false
    Promise.all([loadCodes(frameUrl(sha, t, 'gt.png')), loadCodes(predUrl(sha, t, a, am, 'cls')), loadCodes(predUrl(sha, t, b, bm, 'cls'))])
      .then(([gt, pa, pb]) => {
        if (dead) return
        const ia = classIoU(gt, pa)
        const ib = classIoU(gt, pb)
        setFrameIou({ a: ia.iou, b: ib.iou, ma: ia.mIoU, mb: ib.mIoU })
      })
      .catch((e) => !dead && setFiErr(String(e.message ?? e)))
    return () => {
      dead = true
    }
  }, [sha, t, a, b, am, bm])
  const ra = useResult(a)
  const rb = useResult(b)
  const evalIou = (r: EvalResult | undefined, m: string) => {
    const v = r?.variants?.nominal ?? Object.values(r?.variants ?? {})[0]
    return v?.modes?.[m]
  }
  const ea = evalIou(ra.data, am)
  const eb = evalIou(rb.data, bm)
  const names = meta?.classes ?? []
  const envA = { sha: sha ?? '', t, src: a, src2: null }
  const envB = { sha: sha ?? '', t, src: b, src2: null }
  const envD = { sha: sha ?? '', t, src: a, src2: b }
  const delta = (x: number | null | undefined, y: number | null | undefined) => (x != null && y != null ? y - x : null)

  return (
    <div className="page">
      <h1 className="page-t">Compare</h1>
      <Card title="Side by side" className="cmp-card">
        <div className="filters">
          <ClipPicker value={sha} onChange={(s) => set('sha', s)} split="eval" />
          <SourcePick label="A" src={a} mode={am} onSrc={(s) => set('a', s)} onMode={(m) => set('am', m)} sources={src} modes={modesOf(a)} />
          <SourcePick label="B" src={b} mode={bm} onSrc={(s) => set('b', s)} onMode={(m) => set('bm', m)} sources={src} modes={modesOf(b)} />
          <input className="slider" type="range" min={0} max={T - 1} value={t} onChange={(e) => set('t', e.target.value)} style={{ width: 220 }} />
          <span className="mono">
            frame {t} / {T - 1}
          </span>
        </div>
        {sources.error && <ErrorBox msg={sources.error} retry={sources.reload} />}
        {sources.data && !src.length && (
          <div className="hint" style={{ marginBottom: 8 }}>
            No saved prediction sources yet. Predictions appear once an evaluation suite with saved predictions (e.g. <code>core</code>) has run; the GT panel is shown meanwhile.
          </div>
        )}
        {sha && (
          <div className="cmp-grid">
            <PanelCell spec={{ kind: 'gt' }} env={envA} sync={sync} modes={[]} onChange={() => undefined} fixed title="GT" />
            <PanelCell spec={{ kind: 'pred', mode: am }} env={envA} sync={sync} modes={[]} onChange={() => undefined} fixed title={`A: ${a ?? '-'} ${am}`} />
            <PanelCell spec={{ kind: 'pred', mode: bm }} env={envB} sync={sync} modes={[]} onChange={() => undefined} fixed title={`B: ${b ?? '-'} ${bm}`} />
            <PanelCell spec={{ kind: 'dis', mode: am, mode2: bm }} env={envD} sync={sync} modes={[]} onChange={() => undefined} fixed title="Difference A vs B" />
          </div>
        )}
        {!sha && <Empty title="No clip selected" />}
      </Card>
      <div className="cols2">
        <Card title="Per-class IoU on this frame" actions={frameIou ? <span className="mono">mIoU A {f2(frameIou.ma)} / B {f2(frameIou.mb)}</span> : undefined}>
          {fiErr && <div className="dim">Not available: {fiErr}</div>}
          {!frameIou && !fiErr && a && b && <Loading />}
          {!a && <Empty title="Select two sources" />}
          {frameIou && (
            <table className="tbl compact">
              <thead>
                <tr>
                  <th>Class</th>
                  <th className="num">A</th>
                  <th className="num">B</th>
                  <th className="num">B - A</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {names.map((n, i) => {
                  const d = delta(frameIou.a[i], frameIou.b[i])
                  return (
                    <tr key={n}>
                      <td>{i} {n}</td>
                      <td className="num mono">{f2(frameIou.a[i])}</td>
                      <td className="num mono">{f2(frameIou.b[i])}</td>
                      <td className={`num mono ${d == null ? '' : d > 0.005 ? 'pos' : d < -0.005 ? 'neg' : ''}`}>{d == null ? '-' : (d > 0 ? '+' : '') + d.toFixed(3)}</td>
                      <td style={{ width: 90 }}><span className="dbar"><span style={{ left: d != null && d < 0 ? `${50 + d * 50}%` : '50%', width: `${Math.abs(d ?? 0) * 50}%`, background: d != null && d < 0 ? '#e5484d' : '#3ecf8e' }} /></span></td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          )}
        </Card>
        <Card title="Per-class IoU over the whole evaluation" actions={<span className="dim">nominal variant</span>}>
          {(!a || !b) && <Empty title="Select two sources" />}
          {a && b && (ra.loading || rb.loading) && !ea && <Loading />}
          {a && b && !ea && !eb && !ra.loading && <Empty title="No evaluation result" hint="Per-class IoU comes from results.json of the selected sources." />}
          {ea && eb && (
            <table className="tbl compact">
              <thead>
                <tr>
                  <th>Class</th>
                  <th className="num">A</th>
                  <th className="num">B</th>
                  <th className="num">B - A</th>
                </tr>
              </thead>
              <tbody>
                {names.map((n) => {
                  const d = delta(ea.iou?.[n], eb.iou?.[n])
                  return (
                    <tr key={n}>
                      <td>{n}</td>
                      <td className="num mono">{f2(ea.iou?.[n])}</td>
                      <td className="num mono">{f2(eb.iou?.[n])}</td>
                      <td className={`num mono ${d == null ? '' : d > 0.005 ? 'pos' : d < -0.005 ? 'neg' : ''}`}>{d == null ? '-' : (d > 0 ? '+' : '') + d.toFixed(3)}</td>
                    </tr>
                  )
                })}
                <tr>
                  <td><b>mIoU</b></td>
                  <td className="num mono">{f2(ea.mIoU)}</td>
                  <td className="num mono">{f2(eb.mIoU)}</td>
                  <td className="num mono">{f2(delta(ea.mIoU, eb.mIoU))}</td>
                </tr>
              </tbody>
            </table>
          )}
        </Card>
      </div>
      <Scorecard />
    </div>
  )
}
