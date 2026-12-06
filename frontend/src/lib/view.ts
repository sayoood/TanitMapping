// Shared viewport for synchronised BEV panels. Display-space metres: u = 30 - y (0 = left), v = 100 - x (0 = top = 100 m ahead).
export const WIN_U = 60
export const WIN_V = 100

export class ViewSync {
  cx = WIN_U / 2
  cy = WIN_V / 2
  k = 1
  cursor: { u: number; v: number } | null = null
  private subs = new Set<() => void>()
  subscribe(f: () => void) {
    this.subs.add(f)
    return () => {
      this.subs.delete(f)
    }
  }
  emit() {
    this.subs.forEach((f) => f())
  }
  set(p: Partial<Pick<ViewSync, 'cx' | 'cy' | 'k'>>) {
    Object.assign(this, p)
    this.emit()
  }
  setCursor(c: { u: number; v: number } | null) {
    this.cursor = c
    this.emit()
  }
  reset() {
    this.cx = WIN_U / 2
    this.cy = WIN_V / 2
    this.k = 1
    this.emit()
  }
}

export const baseScale = (W: number, H: number) => Math.min(W / WIN_U, H / WIN_V) * 0.94
export const rigToDisp = (x: number, y: number): [number, number] => [30 - y, 100 - x]
export const dispToRig = (u: number, v: number): [number, number] => [100 - v, 30 - u]

export function niceStep(pxPerM: number): number {
  const targets = [1, 2, 5, 10, 20, 50, 100, 200, 500]
  for (const t of targets) if (t * pxPerM >= 70) return t
  return 500
}
