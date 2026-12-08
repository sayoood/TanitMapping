import { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { DocInfo, useApi } from '../api'
import { Markdown } from '../lib/markdown'
import { Card, Empty, ErrorBox, Loading } from '../ui'

export default function Docs() {
  const { data: docs, error, loading, reload } = useApi<DocInfo[]>('/api/docs')
  const [sp, setSp] = useSearchParams()
  const want = sp.get('doc') ?? 'modes'
  const sel = docs?.find((d) => d.id === want) ?? docs?.[0]
  const [text, setText] = useState<string | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const id = sel?.id

  useEffect(() => {
    if (!id) return
    let dead = false
    setText(null)
    setErr(null)
    fetch(`/api/docs/${id}`)
      .then((r) => (r.ok ? r.text() : Promise.reject(new Error(`${r.status} ${r.statusText}`))))
      .then((t) => !dead && setText(t))
      .catch((e) => !dead && setErr(String(e.message ?? e)))
    return () => {
      dead = true
    }
  }, [id])

  return (
    <div className="page">
      <div className="docs-head">
        <div>
          <h1 className="page-t" style={{ marginBottom: 6 }}>
            Docs &amp; Report
          </h1>
          <div className="dim">The paper and the technical report hold licence-restricted results and stay on the server.</div>
        </div>
        <a className="btn primary docs-paper" href="/api/paper" target="_blank" rel="noreferrer">
          Open the paper (PDF)
        </a>
      </div>
      {error && <ErrorBox msg={error} retry={reload} />}
      {loading && !docs && <Loading />}
      {docs && !docs.length && <Empty title="No documents yet" hint="docs/MODES.md and the technical report appear here once they exist on the server." />}
      {docs && docs.length > 0 && (
        <div className="docs-grid">
          <nav className="docs-list" aria-label="Documents">
            {docs.map((d) => (
              <button key={d.id} className={`docs-i ${d.id === sel?.id ? 'on' : ''}`} onClick={() => setSp({ doc: d.id }, { replace: true })}>
                <b>{d.title}</b>
                <span className="dim">{d.desc}</span>
              </button>
            ))}
          </nav>
          <Card title={sel?.title} className="docs-doc">
            {err && <ErrorBox msg={err} />}
            {!err && text === null && <Loading />}
            {text !== null && <Markdown text={text} />}
          </Card>
        </div>
      )}
    </div>
  )
}
