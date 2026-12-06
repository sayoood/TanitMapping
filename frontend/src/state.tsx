import { createContext, ReactNode, useCallback, useContext, useEffect, useMemo, useState } from 'react'
import { Meta, useApi } from './api'
import type { ClassStyle, RGB } from './lib/raster'

interface Toast {
  id: number
  msg: string
  kind: 'info' | 'ok' | 'err'
}
interface Ctx {
  meta: Meta | undefined
  metaError: string | null
  style: ClassStyle
  setVis: (i: number, v: boolean) => void
  soloVis: (i: number) => void
  setAllVis: (v: boolean) => void
  setOpacity: (o: number) => void
  setShowUnseen: (v: boolean) => void
  toast: (msg: string, kind?: Toast['kind']) => void
  toasts: Toast[]
}
const AppCtx = createContext<Ctx>(null as unknown as Ctx)
export const useApp = () => useContext(AppCtx)

const FALLBACK: RGB[] = [
  [70, 70, 70],
  [66, 114, 196],
  [255, 214, 0],
  [0, 210, 210],
  [255, 60, 220],
  [230, 30, 30],
  [255, 140, 0],
  [90, 200, 90],
]

function load(): { vis: boolean[]; opacity: number; showUnseen: boolean } {
  try {
    const j = JSON.parse(localStorage.getItem('tm.style') ?? '')
    if (Array.isArray(j.vis) && j.vis.length === 8) return j
  } catch {
    /* default */
  }
  return { vis: Array(8).fill(true), opacity: 0.85, showUnseen: false }
}

export function AppProvider({ children }: { children: ReactNode }) {
  const { data: meta, error: metaError } = useApi<Meta>('/api/meta')
  const [st, setSt] = useState(load)
  const [toasts, setToasts] = useState<Toast[]>([])
  useEffect(() => {
    localStorage.setItem('tm.style', JSON.stringify(st))
  }, [st])
  const palette = useMemo<RGB[]>(() => (meta ? (meta.colors.map((c) => [c[0], c[1], c[2]]) as RGB[]) : FALLBACK), [meta])
  const style = useMemo<ClassStyle>(() => ({ palette, vis: st.vis, opacity: st.opacity, showUnseen: st.showUnseen }), [palette, st])
  const toast = useCallback((msg: string, kind: Toast['kind'] = 'info') => {
    const id = Math.random()
    setToasts((t) => [...t.slice(-3), { id, msg, kind }])
    window.setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), kind === 'err' ? 7000 : 3000)
  }, [])
  const ctx: Ctx = {
    meta,
    metaError,
    style,
    setVis: (i, v) => setSt((s) => ({ ...s, vis: s.vis.map((x, k) => (k === i ? v : x)) })),
    soloVis: (i) => setSt((s) => ({ ...s, vis: s.vis.map((_, k) => k === i) })),
    setAllVis: (v) => setSt((s) => ({ ...s, vis: Array(8).fill(v) })),
    setOpacity: (o) => setSt((s) => ({ ...s, opacity: o })),
    setShowUnseen: (v) => setSt((s) => ({ ...s, showUnseen: v })),
    toast,
    toasts,
  }
  return <AppCtx.Provider value={ctx}>{children}</AppCtx.Provider>
}
