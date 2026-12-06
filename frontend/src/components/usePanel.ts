import { useEffect, useMemo, useRef, useState } from 'react'
import { buildPanel, fetchPanel, PanelBuild, PanelData, PanelEnv, PanelError, PanelSpec } from '../lib/panels'
import { useApp } from '../state'

export function usePanel(spec: PanelSpec, env: PanelEnv) {
  const { style, meta } = useApp()
  const [cur, setCur] = useState<{ data: PanelData; key: string } | null>(null)
  const [err, setErr] = useState<PanelError | null>(null)
  const [loading, setLoading] = useState(false)
  const [rev, setRev] = useState(0)
  const pool = useRef<HTMLCanvasElement[]>([])
  const key = `${spec.kind}:${spec.mode ?? ''}:${spec.mode2 ?? ''}`
  useEffect(() => {
    let dead = false
    setLoading(true)
    fetchPanel(spec, env)
      .then((d) => {
        if (dead) return
        setCur({ data: d, key })
        setErr(null)
      })
      .catch((e) => {
        if (dead) return
        setErr(e instanceof PanelError ? e : new PanelError('fail', String(e.message ?? e)))
        setCur(null)
      })
      .finally(() => !dead && setLoading(false))
    return () => {
      dead = true
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, env.sha, env.t, env.src, env.src2])
  const names = meta?.classes ?? []
  const build = useMemo<PanelBuild | null>(() => {
    if (!cur || cur.key !== key) return null
    try {
      return buildPanel(spec, cur.data, style, names, pool.current, () => setRev((r) => r + 1))
    } catch {
      return null
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cur, style, key, rev, names.length])
  let message: { title: string; hint?: string; tone?: 'info' | 'err' } | null = null
  if (err) {
    message =
      err.kind === 'nosrc'
        ? { title: 'No prediction source', hint: 'Predictions appear here once an evaluation run has saved them (see Evaluation).', tone: 'info' }
        : err.kind === 'missing'
          ? { title: 'No saved prediction', hint: err.message, tone: 'info' }
          : { title: 'Could not load', hint: err.message, tone: 'err' }
  }
  return { build, loading, message }
}
