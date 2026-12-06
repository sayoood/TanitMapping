export const f2 = (v: number | null | undefined, d = 3) => (v == null || !Number.isFinite(v) ? '-' : v.toFixed(d))
export const pct = (v: number | null | undefined, d = 1) => (v == null || !Number.isFinite(v) ? '-' : (v * 100).toFixed(d) + '%')
export function dur(s: number | null | undefined): string {
  if (s == null || !Number.isFinite(s) || s < 0) return '-'
  s = Math.round(s)
  const h = Math.floor(s / 3600)
  const m = Math.floor((s % 3600) / 60)
  if (h > 0) return `${h}h ${String(m).padStart(2, '0')}m`
  if (m > 0) return `${m}m ${String(s % 60).padStart(2, '0')}s`
  return `${s}s`
}
export function bytes(n: number): string {
  if (n > 1e9) return (n / 1e9).toFixed(2) + ' GB'
  if (n > 1e6) return (n / 1e6).toFixed(1) + ' MB'
  if (n > 1e3) return (n / 1e3).toFixed(0) + ' kB'
  return n + ' B'
}
export const when = (unixS: number) => new Date(unixS * 1000).toLocaleString(undefined, { dateStyle: 'short', timeStyle: 'short' })
export const ago = (unixS: number) => {
  const d = Date.now() / 1000 - unixS
  if (d < 90) return 'just now'
  if (d < 5400) return `${Math.round(d / 60)} min ago`
  if (d < 86400 * 1.5) return `${Math.round(d / 3600)} h ago`
  return `${Math.round(d / 86400)} d ago`
}
export const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v))
export const short = (s: string, n = 8) => (s.length > n ? s.slice(0, n) : s)
