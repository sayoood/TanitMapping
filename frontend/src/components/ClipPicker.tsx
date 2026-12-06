import { useMemo, useState } from 'react'
import { ClipRow, useApi } from '../api'

export function useClips(split: 'eval' | 'train' | 'all' = 'all') {
  return useApi<ClipRow[]>(`/api/clips?split=${split}&only_frames=true`)
}

/** Searchable clip selector (sha12 prefix or clip id substring). */
export function ClipPicker({ value, onChange, split = 'all', width = 230 }: { value: string | null; onChange: (sha: string) => void; split?: 'eval' | 'train' | 'all'; width?: number }) {
  const { data, loading } = useClips(split)
  const [q, setQ] = useState('')
  const [open, setOpen] = useState(false)
  const matches = useMemo(() => {
    if (!data) return []
    const s = q.trim().toLowerCase()
    const rows = s ? data.filter((c) => c.sha12.startsWith(s) || c.clip_id.toLowerCase().includes(s)) : data
    return rows.slice(0, 60)
  }, [data, q])
  return (
    <div className="picker" style={{ width }} onBlur={(e) => !e.currentTarget.contains(e.relatedTarget as Node) && setOpen(false)}>
      <input
        className="inp mono"
        placeholder={loading ? 'loading clips...' : 'clip sha12 / id'}
        value={open ? q : value ?? ''}
        onFocus={() => {
          setOpen(true)
          setQ('')
        }}
        onChange={(e) => setQ(e.target.value)}
        spellCheck={false}
      />
      {open && (
        <div className="picker-pop" tabIndex={-1}>
          {matches.map((c) => (
            <button
              key={c.sha12}
              className={c.sha12 === value ? 'on' : ''}
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => {
                onChange(c.sha12)
                setOpen(false)
              }}
            >
              <span className="mono">{c.sha12}</span>
              <span className="dim">
                {c.split} - rig {c.rig} - {c.T}f
              </span>
            </button>
          ))}
          {!matches.length && <div className="picker-none">{data ? 'no match' : 'loading...'}</div>}
        </div>
      )}
    </div>
  )
}
