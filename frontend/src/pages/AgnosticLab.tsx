import { useEffect, useMemo, useRef, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { frameUrl, InferResult, jsend, useApi } from '../api'
import { Bars } from '../charts'
import { BevPanel } from '../components/BevPanel'
import { ClipPicker, useClips } from '../components/ClipPicker'
import { PanelLegend } from '../components/Legend'
import type { PanelBuild } from '../lib/panels'
import { Codes, colorizeCodes, dataUrlToCodes, loadCodes, sampleRig } from '../lib/raster'
import { ViewSync } from '../lib/view'
import { useApp } from '../state'
import { Card, ErrorBox, Seg, Spinner } from '../ui'

interface RigForm {
  model: 'pinhole' | 'equidistant' | 'ftheta'
  hfov: number
  width: number
  yaws: string
  pitch: number
  roll: number
  tx: number
  ty: number
  tz: number
  res_scale: number
  recorded: boolean
}
const BASE: RigForm = { model: 'ftheta', hfov: 110, width: 896, yaws: '0', pitch: 0, roll: 0, tx: 0, ty: 0, tz: 0, res_scale: 1, recorded: false }
const PRESETS: { name: string; rig: Partial<RigForm> }[] = [
  { name: 'nominal (recorded camera)', rig: { recorded: true } },
  { name: '3-camera split', rig: { model: 'pinhole', hfov: 60, width: 640, yaws: '42, 0, -42' } },
  { name: '2-camera split', rig: { model: 'pinhole', hfov: 65, width: 640, yaws: '28, -28' } },
  { name: 'tele 35\u00B0', rig: { model: 'pinhole', hfov: 35, width: 768 } },
  { name: 'pinhole 70\u00B0', rig: { model: 'pinhole', hfov: 70, width: 768 } },
  { name: 'pinhole 100\u00B0', rig: { model: 'pinhole', hfov: 100, width: 896 } },
  { name: 'fisheye 120\u00B0', rig: { model: 'equidistant', hfov: 120, width: 960 } },
  { name: 'height +0.4 m', rig: { tz: 0.4 } },
  { name: 'shift -1 m (x)', rig: { tx: -1 } },
  { name: 'yaw +10\u00B0', rig: { yaws: '10' } },
  { name: 'pitch +4\u00B0', rig: { pitch: 4 } },
  { name: 'roll 3\u00B0', rig: { roll: 3 } },
  { name: 'resolution x0.5', rig: { res_scale: 0.5 } },
]
interface Run {
  id: number
  label: string
  sha: string
  t: number
  ckpt: string
  mIoU: number
  ms: number
  n_cams: number
  rig: RigForm
  iou: Record<string, number>
}

const toRig = (f: RigForm) =>
  f.recorded
    ? null
    : {
        model: f.model,
        hfov: f.hfov,
        width: f.width,
        yaws: f.yaws.split(/[ ,;]+/).filter(Boolean).map(Number).filter((x) => Number.isFinite(x)),
        pitch: f.pitch,
        roll: f.roll,
        t: [f.tx, f.ty, f.tz],
        res_scale: f.res_scale,
      }

function Num({ label, v, on, step = 1, min, max, unit }: { label: string; v: number; on: (n: number) => void; step?: number; min?: number; max?: number; unit?: string }) {
  return (
    <label className="fld">
      <span>
        {label} {unit && <em className="dim">{unit}</em>}
      </span>
      <input className="inp" type="number" value={v} step={step} min={min} max={max} onChange={(e) => on(+e.target.value)} />
    </label>
  )
}

export default function AgnosticLab() {
  const { style, meta, toast } = useApp()
  const [sp, setSp] = useSearchParams()
  const clips = useClips('eval')
  const ckpts = useApi<string[]>('/api/checkpoints')
  const sha = sp.get('sha') ?? clips.data?.[0]?.sha12 ?? null
  const T = clips.data?.find((c) => c.sha12 === sha)?.T ?? 200
  const t = Math.min(T - 1, parseInt(sp.get('t') ?? '50') || 0)
  const set = (k: string, v: string) => setSp((p) => { const n = new URLSearchParams(p); n.set(k, v); return n }, { replace: true })
  const [ckpt, setCkpt] = useState('')
  const [rig, setRig] = useState<RigForm>({ ...BASE, recorded: true })
  const [presetName, setPresetName] = useState('nominal (recorded camera)')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [res, setRes] = useState<InferResult | null>(null)
  const [pred, setPred] = useState<Codes | null>(null)
  const [conf, setConf] = useState<Codes | null>(null)
  const [gt, setGt] = useState<Codes | null>(null)
  const [hist, setHist] = useState<Run[]>(() => {
    try {
      return JSON.parse(localStorage.getItem('tm.lab.hist') ?? '[]')
    } catch {
      return []
    }
  })
  const [showOverlay, setShowOverlay] = useState(true)
  const sync = useRef(new ViewSync()).current
  useEffect(() => {
    if (!ckpt && ckpts.data?.length) setCkpt(ckpts.data.find((c) => !/prior/i.test(c)) ?? ckpts.data[0])
  }, [ckpts.data, ckpt])
  useEffect(() => {
    localStorage.setItem('tm.lab.hist', JSON.stringify(hist.slice(0, 30)))
  }, [hist])
  useEffect(() => {
    setGt(null)
    if (sha) loadCodes(frameUrl(sha, t, 'gt.png')).then(setGt, () => setGt(null))
  }, [sha, t])
  const applyPreset = (p: (typeof PRESETS)[number]) => {
    setPresetName(p.name)
    setRig({ ...BASE, ...p.rig })
  }
  const run = async () => {
    if (!sha) return
    setBusy(true)
    setErr(null)
    try {
      const r = await jsend<InferResult>('POST', '/api/infer', { sha12: sha, t, ckpt, rig: toRig(rig) })
      setRes(r)
      const [c, cf] = await Promise.all([dataUrlToCodes('data:image/png;base64,' + r.cls_png), dataUrlToCodes('data:image/png;base64,' + r.conf_png)])
      setPred(c)
      setConf(cf)
      setHist((h) => [{ id: Date.now(), label: presetName, sha, t, ckpt, mIoU: r.mIoU ?? NaN, ms: r.ms, n_cams: r.n_cams, rig, iou: r.iou }, ...h])
    } catch (e: any) {
      const m = String(e.message ?? e)
      setErr(m === 'Internal Server Error' ? 'The server could not run this checkpoint (500). Use a Mode-1 / Mode-2 checkpoint (not a prior/decoder-only run); details are in the server log.' : m)
      toast('Inference failed', 'err')
    } finally {
      setBusy(false)
    }
  }
  const mk = (c: Codes | null, label: string): PanelBuild | null =>
    c ? { layers: [{ canvas: colorizeCodes(c, style), alpha: 1 }], legend: 'sem', sample: (x, y) => { const v = sampleRig(c, x, y); return [`${label} ${v == null ? 'outside' : v === 255 ? 'unseen' : v + ' ' + (meta?.classes[v] ?? '')}`] } } : null
  const bPred = useMemo(() => mk(pred, 'pred'), [pred, style, meta])
  const bGt = useMemo(() => mk(gt, 'GT'), [gt, style, meta])
  const noCkpt = ckpts.data && !ckpts.data.length
  return (
    <div className="page">
      <h1 className="page-t">Agnostic Lab</h1>
      <div className="info">
        <b>Why this shows camera-agnosticism.</b> The mapper is trained with randomised virtual rigs, so it never assumes one fixed camera. Here you re-render the recorded front camera as a different virtual rig (other lens model, field of view, resolution, mounting pitch/roll/height, or several cameras with different yaw) and run the same weights. If the predicted BEV stays close to the ground truth and the mIoU barely moves compared to the nominal rig, the model is using geometry (intrinsics + extrinsics), not memorised pixels of one sensor. See the retention chart on the Evaluation page (agnostic suite) for the full sweep.
      </div>
      <div className="cols2 wide-left">
        <Card title="Virtual rig">
          <div className="filters">
            <ClipPicker value={sha} onChange={(s) => set('sha', s)} split="eval" />
            <label className="tb-f">
              <span>frame</span>
              <input className="slider" type="range" min={0} max={T - 1} value={t} onChange={(e) => set('t', e.target.value)} style={{ width: 160 }} />
              <span className="mono">{t}</span>
            </label>
          </div>
          <div className="fld">
            <span>Checkpoint (Mode-1)</span>
            <input className="inp mono" list="lab-ck" value={ckpt} onChange={(e) => setCkpt(e.target.value)} placeholder={noCkpt ? 'no checkpoint exists yet' : 'runs/<run>/ckpt_best.pt'} spellCheck={false} />
            <datalist id="lab-ck">{(ckpts.data ?? []).map((c) => <option key={c} value={c} />)}</datalist>
            {noCkpt && <small className="dim">The first Mode-1 checkpoint is still training; inference will fail until one exists.</small>}
          </div>
          <div className="fld">
            <span>Presets</span>
            <div className="chips">
              {PRESETS.map((p) => (
                <button key={p.name} className={`chip ${presetName === p.name ? 'on' : ''}`} onClick={() => applyPreset(p)}>
                  {p.name}
                </button>
              ))}
            </div>
          </div>
          <label className="chk" style={{ margin: '6px 0' }}>
            <input type="checkbox" checked={rig.recorded} onChange={(e) => { setRig({ ...rig, recorded: e.target.checked }); setPresetName('custom') }} /> use the recorded camera (rig = null, nominal)
          </label>
          <fieldset disabled={rig.recorded} className={`rigform ${rig.recorded ? 'off' : ''}`}>
            <div className="form two">
              <label className="fld">
                <span>Camera model</span>
                <select className="inp" value={rig.model} onChange={(e) => { setRig({ ...rig, model: e.target.value as RigForm['model'] }); setPresetName('custom') }}>
                  <option value="pinhole">pinhole</option>
                  <option value="equidistant">equidistant (fisheye)</option>
                  <option value="ftheta">f-theta</option>
                </select>
              </label>
              <Num label="HFOV" unit="deg" v={rig.hfov} on={(n) => setRig({ ...rig, hfov: n })} min={10} max={190} />
              <Num label="Image width" unit="px" v={rig.width} on={(n) => setRig({ ...rig, width: n })} step={32} min={128} max={2048} />
              <label className="fld">
                <span>Yaws <em className="dim">deg; one per camera</em></span>
                <input className="inp mono" value={rig.yaws} onChange={(e) => { setRig({ ...rig, yaws: e.target.value }); setPresetName('custom') }} />
              </label>
              <Num label="Pitch" unit="deg" v={rig.pitch} on={(n) => setRig({ ...rig, pitch: n })} step={0.5} />
              <Num label="Roll" unit="deg" v={rig.roll} on={(n) => setRig({ ...rig, roll: n })} step={0.5} />
              <Num label="Translation dx" unit="m" v={rig.tx} on={(n) => setRig({ ...rig, tx: n })} step={0.1} />
              <Num label="Translation dy" unit="m" v={rig.ty} on={(n) => setRig({ ...rig, ty: n })} step={0.1} />
              <Num label="Translation dz" unit="m" v={rig.tz} on={(n) => setRig({ ...rig, tz: n })} step={0.1} />
              <Num label="Resolution scale" v={rig.res_scale} on={(n) => setRig({ ...rig, res_scale: n })} step={0.05} min={0.25} max={2} />
            </div>
          </fieldset>
          <div className="row-btns">
            <button className="btn primary" onClick={run} disabled={busy || !sha || !ckpt} title={!ckpt ? 'Select a checkpoint' : ''}>
              {busy ? <><Spinner small /> Running...</> : 'Run inference'}
            </button>
            <span className="dim">{rig.recorded ? 'nominal rig' : `${toRig(rig)!.yaws.length || 1} camera(s)`}</span>
          </div>
          {err && <ErrorBox msg={err} />}
        </Card>
        <div>
          <Card title="Result" actions={res ? <span className="mono">mIoU {res.mIoU == null ? '-' : res.mIoU.toFixed(3)} - {res.ms.toFixed(0)} ms - {res.n_cams} cam</span> : undefined}>
            {!res && !busy && <div className="dim">Run an inference to see the virtual camera images, the predicted BEV against GT, mIoU and latency here.</div>}
            {busy && <div className="dim"><Spinner small /> inference running on the server...</div>}
            {res && (
              <>
                <div className="cams-h">
                  <span className="sub-h">Virtual cameras ({res.n_cams}, {res.image_hw?.join(' x ')} px)</span>
                  <Seg small value={showOverlay ? 'ov' : 'raw'} onChange={(v) => setShowOverlay(v === 'ov')} options={[{ value: 'ov', label: 'overlay' }, { value: 'raw', label: 'raw' }]} />
                </div>
                <div className="cams">
                  {res.cams.map((c, i) => (
                    <img key={i} src={`data:image/jpeg;base64,${showOverlay ? c.overlay : c.raw}`} alt={`virtual camera ${i}`} />
                  ))}
                </div>
              </>
            )}
          </Card>
        </div>
      </div>
      <Card title="Predicted BEV vs ground truth">
        <div className="lab-bev">
          <BevPanel title="Prediction (virtual rig)" build={bPred} sync={sync} message={!pred ? { title: 'No result yet', hint: 'Run an inference' } : null} legend={bPred ? <PanelLegend kind="sem" /> : null} />
          <BevPanel title="Ground truth" build={bGt} sync={sync} message={!gt ? { title: 'Loading GT', tone: 'info' } : null} />
          <div className="lab-iou">
            <div className="sub-h">IoU per class</div>
            {res ? <Bars labelW={120} items={Object.entries(res.iou).map(([k, v]) => ({ label: /^\d+$/.test(k) ? `${k} ${meta?.classes[+k] ?? ''}` : k, value: v }))} /> : <div className="dim">-</div>}
          </div>
        </div>
      </Card>
      <Card title={`Run history (${hist.length})`} actions={hist.length ? <button className="btn sm" onClick={() => setHist([])}>clear</button> : undefined}>
        {!hist.length ? (
          <div className="dim">Runs are listed here so you can compare variants (kept in this browser).</div>
        ) : (
          <div className="cols2">
            <div className="tbl-wrap">
              <table className="tbl hov compact">
                <thead>
                  <tr>
                    <th>Variant</th>
                    <th>Clip / frame</th>
                    <th className="num">Cams</th>
                    <th className="num">mIoU</th>
                    <th className="num">ms</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {hist.map((h) => (
                    <tr key={h.id}>
                      <td>{h.label}</td>
                      <td className="mono dim">{h.sha.slice(0, 8)} / {h.t}</td>
                      <td className="num">{h.n_cams}</td>
                      <td className="num mono">{Number.isFinite(h.mIoU) ? h.mIoU.toFixed(3) : '-'}</td>
                      <td className="num mono">{h.ms.toFixed(0)}</td>
                      <td>
                        <button className="btn sm ghost" onClick={() => { setRig(h.rig); setPresetName(h.label) }}>use rig</button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <Bars labelW={160} items={hist.slice(0, 12).map((h) => ({ label: `${h.label} (${h.t})`, value: Number.isFinite(h.mIoU) ? h.mIoU : null }))} />
          </div>
        )}
      </Card>
    </div>
  )
}
