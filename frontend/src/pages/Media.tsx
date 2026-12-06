import { useMemo, useState } from 'react'
import { MediaItem, useApi } from '../api'
import { bytes, when } from '../lib/format'
import { Card, Empty, ErrorBox, Loading, Modal } from '../ui'

const kind = (p: string) => (/\.(mp4|webm)$/i.test(p) ? 'video' : /\.(png|jpg|jpeg|gif)$/i.test(p) ? 'image' : 'file')

export default function Media() {
  const { data, error, loading, reload } = useApi<MediaItem[]>('/api/media')
  const [big, setBig] = useState<MediaItem | null>(null)
  const groups = useMemo(() => {
    const g: Record<string, MediaItem[]> = {}
    for (const m of data ?? []) {
      const d = m.path.includes('/') ? m.path.slice(0, m.path.lastIndexOf('/')) : '(root)'
      ;(g[d] ??= []).push(m)
    }
    return g
  }, [data])
  return (
    <div className="page">
      <h1 className="page-t">Media</h1>
      <div className="info warn">Media on this page (videos, figures) contain licence-restricted camera data. They stay on the server (served from /media) - do not download or redistribute them.</div>
      {error && <ErrorBox msg={error} retry={reload} />}
      {loading && !data && <Loading />}
      {data && !data.length && <Empty title="No media yet" hint="Render an overlay video from Pipelines (render_video); figures from the evaluation scripts land here too." />}
      {Object.entries(groups).map(([dir, items]) => (
        <Card key={dir} title={`${dir} (${items.length})`}>
          <div className="gallery">
            {items.map((m) => {
              const k = kind(m.path)
              const name = m.path.split('/').pop()
              return (
                <figure key={m.path} className="media-i">
                  {k === 'video' && <video src={`/media/${m.path}`} controls preload="metadata" />}
                  {k === 'image' && <img src={`/media/${m.path}`} alt={name} loading="lazy" onClick={() => setBig(m)} />}
                  {k === 'file' && (
                    <a className="btn" href={`/media/${m.path}`} target="_blank" rel="noreferrer">
                      Open {name}
                    </a>
                  )}
                  <figcaption>
                    <span className="mono">{name}</span>
                    <span className="dim">
                      {bytes(m.bytes)} - {when(m.mtime)}
                    </span>
                  </figcaption>
                </figure>
              )
            })}
          </div>
        </Card>
      ))}
      {big && (
        <Modal title={big.path} onClose={() => setBig(null)} wide>
          <img src={`/media/${big.path}`} alt={big.path} style={{ maxWidth: '100%', display: 'block', margin: '0 auto' }} />
        </Modal>
      )}
    </div>
  )
}
