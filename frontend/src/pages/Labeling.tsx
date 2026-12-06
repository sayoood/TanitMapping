import { useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { jsend, Label, useApi } from '../api'
import { LabelFields, LabelForm, describeGeom } from '../components/Labels'
import { kindColor } from '../lib/draw'
import { when } from '../lib/format'
import { useApp } from '../state'
import { Card, Empty, ErrorBox, Loading, Modal } from '../ui'

export default function Labeling() {
  const { meta, toast } = useApp()
  const { data, error, loading, reload } = useApi<Label[]>('/api/labels')
  const [kind, setKind] = useState('')
  const [sha, setSha] = useState('')
  const [sev, setSev] = useState(0)
  const [q, setQ] = useState('')
  const [edit, setEdit] = useState<Label | null>(null)
  const [fields, setFields] = useState<LabelFields>({ kind: 'anomaly', severity: 1, classes: [], note: '' })
  const [range, setRange] = useState<[number, number]>([0, 0])
  const [del, setDel] = useState<Label | null>(null)
  const rows = useMemo(
    () =>
      (data ?? []).filter(
        (l) => (!kind || l.kind === kind) && (!sev || l.severity === sev) && (!sha || l.sha12.startsWith(sha.trim())) && (!q || l.note.toLowerCase().includes(q.toLowerCase())),
      ),
    [data, kind, sev, sha, q],
  )
  const counts = useMemo(() => {
    const m: Record<string, number> = {}
    for (const l of data ?? []) m[l.kind] = (m[l.kind] ?? 0) + 1
    return m
  }, [data])
  const openEdit = (l: Label) => {
    setEdit(l)
    setFields({ kind: l.kind, severity: l.severity, classes: l.classes, note: l.note })
    setRange([l.t_start, l.t_end])
  }
  const save = async () => {
    if (!edit) return
    try {
      await jsend('PUT', `/api/labels/${edit.id}`, { ...fields, t_start: Math.min(...range), t_end: Math.max(...range) })
      toast(`Label #${edit.id} updated`, 'ok')
      setEdit(null)
      reload()
    } catch (e: any) {
      toast(`Update failed: ${e.message}`, 'err')
    }
  }
  const remove = async () => {
    if (!del) return
    try {
      await jsend('DELETE', `/api/labels/${del.id}`)
      toast(`Label #${del.id} deleted`, 'ok')
      setDel(null)
      reload()
    } catch (e: any) {
      toast(`Delete failed: ${e.message}`, 'err')
    }
  }
  return (
    <div className="page">
      <h1 className="page-t">Labeling</h1>
      <Card
        title={`Labels (${rows.length}${data && rows.length !== data.length ? ` of ${data.length}` : ''})`}
        actions={
          <>
            <a className="btn sm" href="/api/labels/export" download="tanitmap_labels.json">
              Export JSON
            </a>
            <Link className="btn sm primary" to="/explorer" title="Open a clip in Replay and press L to label">
              New label (pick a clip)
            </Link>
          </>
        }
      >
        <div className="filters">
          <select className="inp" value={kind} onChange={(e) => setKind(e.target.value)}>
            <option value="">all kinds</option>
            {(meta?.label_kinds ?? []).map((k) => (
              <option key={k} value={k}>
                {k.replace(/_/g, ' ')} {counts[k] ? `(${counts[k]})` : ''}
              </option>
            ))}
          </select>
          <select className="inp" value={sev} onChange={(e) => setSev(+e.target.value)}>
            <option value={0}>any severity</option>
            <option value={1}>1 minor</option>
            <option value={2}>2 medium</option>
            <option value={3}>3 severe</option>
          </select>
          <input className="inp mono" placeholder="clip sha12" value={sha} onChange={(e) => setSha(e.target.value)} style={{ width: 140 }} />
          <input className="inp" placeholder="search notes" value={q} onChange={(e) => setQ(e.target.value)} style={{ width: 200 }} />
        </div>
        {error && <ErrorBox msg={error} retry={reload} />}
        {loading && !data && <Loading />}
        {data && !data.length && <Empty title="No labels yet" hint="Open a clip in Replay, switch on Label mode (L), draw a polygon, rectangle or point on a BEV panel or the camera view, and save it." />}
        {data && data.length > 0 && !rows.length && <Empty title="No labels match the filters" />}
        {rows.length > 0 && (
          <div className="tbl-wrap">
            <table className="tbl hov">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Clip</th>
                  <th>Frames</th>
                  <th>Kind</th>
                  <th>Sev</th>
                  <th>View</th>
                  <th>Geometry</th>
                  <th>Classes</th>
                  <th>Note</th>
                  <th>Created</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {rows.map((l) => (
                  <tr key={l.id}>
                    <td className="mono">{l.id}</td>
                    <td className="mono">{l.sha12}</td>
                    <td className="mono">{l.t_start === l.t_end ? l.t_start : `${l.t_start}-${l.t_end}`}</td>
                    <td>
                      <span className="kind" style={{ borderColor: kindColor(l.kind), color: kindColor(l.kind) }}>
                        {l.kind.replace(/_/g, ' ')}
                      </span>
                    </td>
                    <td>{l.severity}</td>
                    <td>{l.view}</td>
                    <td className="dim">{describeGeom(l.geometry)}</td>
                    <td>{l.classes.map((c) => meta?.classes[c] ?? c).join(', ')}</td>
                    <td className="note">{l.note}</td>
                    <td className="dim">{when(l.created)}</td>
                    <td className="nowrap">
                      <Link className="btn sm" to={`/replay/${l.sha12}?t=${l.t_start}&label_id=${l.id}`}>
                        Jump
                      </Link>{' '}
                      <button className="btn sm" onClick={() => openEdit(l)}>
                        Edit
                      </button>{' '}
                      <button className="btn sm danger" onClick={() => setDel(l)}>
                        Delete
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
      {edit && (
        <Modal title={`Edit label #${edit.id} (clip ${edit.sha12})`} onClose={() => setEdit(null)}>
          <LabelForm value={fields} onChange={setFields} />
          <div className="fld">
            <span>Frame range</span>
            <div className="range-row">
              <input className="inp sm num" type="number" value={range[0]} onChange={(e) => setRange([+e.target.value, range[1]])} />
              <span className="dim">to</span>
              <input className="inp sm num" type="number" value={range[1]} onChange={(e) => setRange([range[0], +e.target.value])} />
            </div>
          </div>
          <div className="hint">Geometry is edited in Replay (use Jump, draw a new shape, Update label).</div>
          <div className="row-btns">
            <button className="btn primary" onClick={save}>
              Save
            </button>
            <button className="btn" onClick={() => setEdit(null)}>
              Cancel
            </button>
          </div>
        </Modal>
      )}
      {del && (
        <Modal title="Delete label?" onClose={() => setDel(null)}>
          <p>
            Delete label <b>#{del.id}</b> ({del.kind.replace(/_/g, ' ')}, clip {del.sha12}, frames {del.t_start}-{del.t_end})? This cannot be undone.
          </p>
          <div className="row-btns">
            <button className="btn danger" onClick={remove}>
              Delete
            </button>
            <button className="btn" onClick={() => setDel(null)}>
              Cancel
            </button>
          </div>
        </Modal>
      )}
    </div>
  )
}
