import { CSSProperties, ReactNode, useEffect, useRef } from 'react'
import { useApp } from './state'

export function Card({
  title,
  actions,
  children,
  className = '',
  style,
  flush,
}: {
  title?: ReactNode
  actions?: ReactNode
  children?: ReactNode
  className?: string
  style?: CSSProperties
  flush?: boolean
}) {
  return (
    <section className={`card ${className}`} style={style}>
      {(title || actions) && (
        <header className="card-h">
          <h3>{title}</h3>
          <div className="card-a">{actions}</div>
        </header>
      )}
      <div className={flush ? 'card-b flush' : 'card-b'}>{children}</div>
    </section>
  )
}

export function Progress({ value, tone = 'accent', label, thin }: { value: number; tone?: 'accent' | 'ok' | 'warn' | 'bad'; label?: ReactNode; thin?: boolean }) {
  const v = Math.max(0, Math.min(1, Number.isFinite(value) ? value : 0))
  return (
    <div className={`prog ${thin ? 'thin' : ''}`} title={`${(v * 100).toFixed(1)}%`}>
      <div className={`prog-f ${tone}`} style={{ width: `${v * 100}%` }} />
      {label && <span className="prog-l">{label}</span>}
    </div>
  )
}

export const Spinner = ({ small }: { small?: boolean }) => <span className={`spin ${small ? 'sm' : ''}`} role="status" aria-label="loading" />

export function Empty({ title, hint, children, icon }: { title: ReactNode; hint?: ReactNode; children?: ReactNode; icon?: string }) {
  return (
    <div className="empty">
      <div className="empty-i">{icon ?? '\u2205'}</div>
      <div className="empty-t">{title}</div>
      {hint && <div className="empty-h">{hint}</div>}
      {children}
    </div>
  )
}

export function ErrorBox({ msg, retry }: { msg: string; retry?: () => void }) {
  return (
    <div className="errbox" role="alert">
      <span>{msg}</span>
      {retry && (
        <button className="btn sm" onClick={retry}>
          Retry
        </button>
      )}
    </div>
  )
}

export function Loading({ label }: { label?: string }) {
  return (
    <div className="loading">
      <Spinner /> <span>{label ?? 'Loading'}</span>
    </div>
  )
}

export function Seg<T extends string>({ options, value, onChange, small }: { options: { value: T; label: ReactNode; title?: string }[]; value: T; onChange: (v: T) => void; small?: boolean }) {
  return (
    <div className={`seg ${small ? 'sm' : ''}`} role="group">
      {options.map((o) => (
        <button key={o.value} className={o.value === value ? 'on' : ''} title={o.title} onClick={() => onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  )
}

export function Modal({ title, onClose, children, wide }: { title: ReactNode; onClose: () => void; children: ReactNode; wide?: boolean }) {
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [onClose])
  return (
    <div className="modal-bg" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className={`modal ${wide ? 'wide' : ''}`} role="dialog" aria-modal>
        <header>
          <h3>{title}</h3>
          <button className="btn ghost sm" onClick={onClose} aria-label="Close">
            {'\u2715'}
          </button>
        </header>
        <div className="modal-b">{children}</div>
      </div>
    </div>
  )
}

export function Toasts() {
  const { toasts } = useApp()
  return (
    <div className="toasts" aria-live="polite">
      {toasts.map((t) => (
        <div key={t.id} className={`toast ${t.kind}`}>
          {t.msg}
        </div>
      ))}
    </div>
  )
}

export const Kbd = ({ children }: { children: ReactNode }) => <kbd>{children}</kbd>

/** Register global shortcuts. Handlers receive the event; return true to preventDefault. Ignored while typing in inputs. */
export function useHotkeys(handler: (e: KeyboardEvent) => boolean | void, deps: unknown[] = []) {
  const ref = useRef(handler)
  ref.current = handler
  useEffect(() => {
    const f = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement | null
      if (el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT' || el.isContentEditable)) return
      if (e.ctrlKey || e.metaKey || e.altKey) return
      if (ref.current(e)) e.preventDefault()
    }
    window.addEventListener('keydown', f)
    return () => window.removeEventListener('keydown', f)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)
}

export function useElementSize<T extends HTMLElement>() {
  const ref = useRef<T>(null)
  return ref
}

const ICONS: Record<string, string> = {
  dashboard: 'M3 3h7v9H3zM14 3h7v5h-7zM14 12h7v9h-7zM3 16h7v5H3z',
  explorer: 'M4 6h16M4 12h16M4 18h10',
  replay: 'M8 5v14l11-7z',
  world: 'M12 3a9 9 0 100 18 9 9 0 000-18zM3 12h18M12 3c3 3 3 15 0 18M12 3c-3 3-3 15 0 18',
  compare: 'M4 4h7v16H4zM13 4h7v16h-7z',
  eval: 'M4 20V10M10 20V4M16 20v-8M22 20H2',
  label: 'M4 4h9l7 7-9 9-7-7zM8.5 8.5h.01',
  pipelines: 'M5 5h5v5H5zM14 14h5v5h-5zM10 7.5h4a2 2 0 012 2V14',
  lab: 'M9 3h6M10 3v6l-5 9a2 2 0 002 3h10a2 2 0 002-3l-5-9V3',
  docs: 'M6 3h9l4 4v14H6zM14 3v5h5M9 13h7M9 17h7',
  media: 'M3 5h18v14H3zM10 9l5 3-5 3z',
}
export const Icon = ({ name, size = 18 }: { name: string; size?: number }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
    <path d={ICONS[name] ?? ''} />
  </svg>
)
