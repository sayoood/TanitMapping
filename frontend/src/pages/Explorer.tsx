import { useMemo } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { ClipRow, useApi } from '../api'
import { Card, Empty, ErrorBox, Loading, Seg } from '../ui'

const PAGE = 100
type SortKey = 'sha12' | 'clip_id' | 'split' | 'rig' | 'T' | 'm1' | 'm2' | 'm3'

function Score({ v }: { v: number | undefined }) {
  if (v == null) return <span className="dim">-</span>
  return (
    <span className="score">
      <span className="score-b" style={{ width: `${Math.min(1, v) * 100}%` }} />
      <span className="mono">{v.toFixed(3)}</span>
    </span>
  )
}

export default function Explorer() {
  const [sp, setSp] = useSearchParams()
  const nav = useNavigate()
  const q = sp.get('q') ?? ''
  const split = (sp.get('split') ?? 'eval') as 'eval' | 'train' | 'all'
  const rig = sp.get('rig') ?? 'all'
  const frames = sp.get('frames') !== '0'
  const sort = (sp.get('sort') ?? 'sha12') as SortKey
  const dir = sp.get('dir') === 'desc' ? -1 : 1
  const page = Math.max(0, parseInt(sp.get('page') ?? '0') || 0)
  const { data, error, loading, reload } = useApi<ClipRow[]>(`/api/clips?split=${split}&only_frames=${frames}`)
  const set = (k: string, v: string | null) =>
    setSp((p) => {
      const n = new URLSearchParams(p)
      if (v == null || v === '') n.delete(k)
      else n.set(k, v)
      if (k !== 'page') n.delete('page')
      return n
    }, { replace: true })
  const rows = useMemo(() => {
    let r = data ?? []
    const s = q.trim().toLowerCase()
    if (s) r = r.filter((c) => c.sha12.startsWith(s) || c.clip_id.toLowerCase().includes(s))
    if (rig !== 'all') r = r.filter((c) => c.rig === rig)
    const val = (c: ClipRow): any => (sort === 'm1' || sort === 'm2' || sort === 'm3' ? c.scores?.[sort] ?? null : (c as any)[sort])
    return [...r].sort((a, b) => {
      const x = val(a)
      const y = val(b)
      if (x == null && y == null) return 0
      if (x == null) return 1
      if (y == null) return -1
      return (x < y ? -1 : x > y ? 1 : 0) * dir
    })
  }, [data, q, rig, sort, dir])
  const pages = Math.max(1, Math.ceil(rows.length / PAGE))
  const cur = Math.min(page, pages - 1)
  const th = (k: SortKey, label: string, num?: boolean) => (
    <th className={`sortable ${num ? 'num' : ''}`} onClick={() => setSp((p) => { const n = new URLSearchParams(p); n.set('sort', k); n.set('dir', sort === k && dir === 1 ? 'desc' : 'asc'); return n }, { replace: true })}>
      {label} {sort === k ? (dir === 1 ? '\u25B2' : '\u25BC') : ''}
    </th>
  )
  const hasScores = (data ?? []).some((c) => Object.keys(c.scores ?? {}).length)
  return (
    <div className="page">
      <h1 className="page-t">Explorer</h1>
      <Card>
        <div className="filters">
          <input className="inp" placeholder="Search sha12 / clip id" value={q} onChange={(e) => set('q', e.target.value)} style={{ width: 260 }} autoFocus />
          <label className="fld-inline">
            split
            <Seg small value={split} onChange={(v) => set('split', v === 'eval' ? null : v)} options={[{ value: 'eval', label: 'eval' }, { value: 'train', label: 'train' }, { value: 'all', label: 'all' }]} />
          </label>
          <label className="fld-inline">
            rig
            <Seg small value={rig} onChange={(v) => set('rig', v === 'all' ? null : v)} options={[{ value: 'all', label: 'all' }, { value: 'A', label: 'A' }, { value: 'B', label: 'B' }]} />
          </label>
          <label className="chk">
            <input type="checkbox" checked={frames} onChange={(e) => set('frames', e.target.checked ? null : '0')} /> only clips with camera frames
          </label>
          <span className="grow" />
          <span className="dim">{rows.length.toLocaleString()} clips</span>
        </div>
        {error && <ErrorBox msg={error} retry={reload} />}
        {loading && !data && <Loading label="Loading clips" />}
        {data && !rows.length && <Empty title="No clips match" hint="Adjust the filters; clips without camera frames are hidden unless you untick the frames filter." />}
        {rows.length > 0 && (
          <div className="tbl-wrap">
            <table className="tbl hov">
              <thead>
                <tr>
                  {th('sha12', 'Clip')}
                  {th('clip_id', 'Clip id')}
                  {th('split', 'Split')}
                  {th('rig', 'Rig')}
                  {th('T', 'Frames', true)}
                  {th('m1', 'mIoU M1', true)}
                  {th('m2', 'mIoU M2', true)}
                  {th('m3', 'mIoU M3', true)}
                  <th />
                </tr>
              </thead>
              <tbody>
                {rows.slice(cur * PAGE, (cur + 1) * PAGE).map((c) => (
                  <tr key={c.sha12} onClick={() => nav(`/replay/${c.sha12}`)} className="click">
                    <td className="mono">{c.sha12}</td>
                    <td className="mono dim">{c.clip_id}</td>
                    <td>{c.split}</td>
                    <td>{c.rig}</td>
                    <td className="num mono">{c.T}</td>
                    <td className="num"><Score v={c.scores?.m1} /></td>
                    <td className="num"><Score v={c.scores?.m2} /></td>
                    <td className="num"><Score v={c.scores?.m3} /></td>
                    <td className="num" onClick={(e) => e.stopPropagation()}>
                      <Link to={`/replay/${c.sha12}`} className="btn sm">Replay</Link> <Link to={`/world/${c.sha12}`} className="btn sm">Map</Link>
                      {!c.has_frames && <span className="tag warn" title="no camera frames on the server">GT only</span>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {!hasScores && data && <div className="hint" style={{ marginTop: 8 }}>mIoU columns fill in once a quick/core evaluation has finished (shown as - until then).</div>}
        {pages > 1 && (
          <div className="pager">
            <button className="btn sm" disabled={cur === 0} onClick={() => set('page', String(cur - 1))}>Prev</button>
            <span className="mono">page {cur + 1} / {pages}</span>
            <button className="btn sm" disabled={cur >= pages - 1} onClick={() => set('page', String(cur + 1))}>Next</button>
          </div>
        )}
      </Card>
    </div>
  )
}
