import { useMemo, useState } from 'react'
import { MediaCatalog, MediaItem, useApi } from '../api'
import { bytes, when } from '../lib/format'
import { Card, Empty, ErrorBox, Loading, Modal } from '../ui'

const kind = (p: string) => (/\.(mp4|webm)$/i.test(p) ? 'video' : /\.(png|jpg|jpeg|gif)$/i.test(p) ? 'image' : 'file')


export default function Media() {
  const { data, error, loading, reload } = useApi<MediaCatalog>('/api/media')
  const [big, setBig] = useState<MediaItem | null>(null)
  const [cat, setCat] = useState('')
  const [clip, setClip] = useState('')
  const [run, setRun] = useState('')
  const [q, setQ] = useState('')

  const items = data?.items ?? []
  const scenes = data?.clips ?? {} // scene labels per clip id, from the server catalog
  const runInfo = data?.runs ?? {}
  const clipLabel = (c: string) => (c ? (scenes[c] ? `${c} - ${scenes[c]}` : c) : '')
  const clips = useMemo(() => [...new Set(items.map((m) => m.clip).filter(Boolean))].sort(), [items])
  const runs = useMemo(() => [...new Set(items.map((m) => m.run).filter(Boolean))].sort(), [items])

  const shown = useMemo(() => {
    const t = q.trim().toLowerCase()
    return items.filter(
      (m) =>
        (!clip || m.clip === clip) &&
        (!run || m.run === run) &&
        (!t || `${m.path} ${m.title} ${m.tags.join(' ')} ${scenes[m.clip] ?? ''}`.toLowerCase().includes(t)),
    )
  }, [items, clip, run, q])

  const sections = useMemo(() => {
    return (data?.categories ?? []).map((c) => {
      const its = shown.filter((m) => m.category === c.id).sort((a, b) => b.mtime - a.mtime)
      // group by clip for videos / by run + variant for panels and checks
      const byClip = c.id === 'colour_zoom' || c.id === 'colour_full' || c.id === 'semantic'
      const g = new Map<string, MediaItem[]>()
      for (const m of its) {
        const key = byClip ? clipLabel(m.clip) || '(no clip)' : c.id === 'colour_panels' ? `${m.run} / ${m.layout}` : c.id === 'checks' ? m.layout : ''
        if (!g.has(key)) g.set(key, [])
        g.get(key)!.push(m)
      }
      return { cat: c, count: its.length, groups: [...g.entries()] }
    })
  }, [data, shown])

  const totalCount = (id: string) => items.filter((m) => m.category === id).length
  const jump = (id: string) => {
    setCat(id)
    if (id) document.getElementById(`media-${id}`)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  return (
    <div className="page">
      <h1 className="page-t">Media</h1>
      <div className="info warn">Media on this page (videos, figures) contain licence-restricted camera data. They stay on the server (served from /media) - do not download or redistribute them.</div>
      {error && <ErrorBox msg={error} retry={reload} />}
      {loading && !data && <Loading />}
      {data && !items.length && <Empty title="No media yet" hint="Render an overlay video from Pipelines (render_video); figures from the evaluation scripts land here too." />}
      {data && items.length > 0 && (
        <div className="media-bar">
          <div className="chips">
            <button className={`chip ${cat === '' ? 'on' : ''}`} onClick={() => jump('')}>
              All ({items.length})
            </button>
            {data.categories
              .filter((c) => totalCount(c.id) > 0)
              .map((c) => (
                <button key={c.id} className={`chip ${cat === c.id ? 'on' : ''}`} onClick={() => jump(c.id)} title={c.desc}>
                  {c.title} ({totalCount(c.id)})
                </button>
              ))}
          </div>
          <div className="row">
            <label className="tb-f">
              Clip
              <select className="inp" value={clip} onChange={(e) => setClip(e.target.value)}>
                <option value="">all clips</option>
                {clips.map((c) => (
                  <option key={c} value={c}>
                    {clipLabel(c)}
                  </option>
                ))}
              </select>
            </label>
            <label className="tb-f">
              Run
              <select className="inp" value={run} onChange={(e) => setRun(e.target.value)}>
                <option value="">all runs</option>
                {runs.map((r) => (
                  <option key={r} value={r}>
                    {runInfo[r] ? `${r} - ${runInfo[r]}` : r}
                  </option>
                ))}
              </select>
            </label>
            <input className="inp" placeholder="Search title, tag, file name" value={q} onChange={(e) => setQ(e.target.value)} style={{ width: 240 }} />
            {(clip || run || q) && (
              <button
                className="btn sm ghost"
                onClick={() => {
                  setClip('')
                  setRun('')
                  setQ('')
                }}
              >
                Clear filters
              </button>
            )}
            <span className="dim">{shown.length} of {items.length} files</span>
          </div>
        </div>
      )}
      {sections
        .filter((s) => (cat ? s.cat.id === cat : true) && s.count > 0)
        .map(({ cat: c, count, groups }) => (
          <section key={c.id} id={`media-${c.id}`} className="media-sec">
            <Card title={`${c.title} (${count})`}>
              <p className="hint" style={{ marginTop: 0, maxWidth: '100ch' }}>{c.desc}</p>
              {groups.map(([g, its]) => (
                <div key={g} className="media-grp">
                  {g && <h4>{g} <span className="dim">({its.length})</span></h4>}
                  <div className="gallery">
                    {its.map((m) => {
                      const k = kind(m.path)
                      const name = m.path.split('/').pop()
                      return (
                        <figure key={m.path} className="media-i" title={m.path}>
                          {k === 'video' && <video src={`/media/${m.path}`} controls preload="metadata" />}
                          {k === 'image' && <img src={`/media/${m.path}`} alt={m.title} loading="lazy" onClick={() => setBig(m)} />}
                          {k === 'file' && (
                            <a className="btn" href={`/media/${m.path}`} target="_blank" rel="noreferrer">
                              Open {name}
                            </a>
                          )}
                          <figcaption>
                            <span className="media-t">{m.title}</span>
                            {m.tags.length > 0 && (
                              <span className="tags">
                                {m.tags.map((t) => (
                                  <span key={t} className="tag">
                                    {t}
                                  </span>
                                ))}
                              </span>
                            )}
                            <span className="dim">
                              {bytes(m.bytes)} - {when(m.mtime)}
                            </span>
                          </figcaption>
                        </figure>
                      )
                    })}
                  </div>
                </div>
              ))}
            </Card>
          </section>
        ))}
      {data && items.length > 0 && !shown.length && <Empty title="No files match the filters" />}
      {big && (
        <Modal title={`${big.title} - ${big.path}`} onClose={() => setBig(null)} wide>
          {big.desc && <div className="hint">{big.desc}</div>}
          <img src={`/media/${big.path}`} alt={big.title} style={{ maxWidth: '100%', display: 'block', margin: '0 auto' }} />
        </Modal>
      )}
    </div>
  )
}
