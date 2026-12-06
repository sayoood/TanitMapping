import { frameUrl, predUrl } from '../api'
import { ClassStyle, Codes, colorizeCodes, confMap, disagreeMap, errorMap, ERR_COLORS, Img, loadCodes, loadOrtho, peekCodes, peekOrtho, sampleRig, UNSEEN } from './raster'

export type PanelKind = 'gt' | 'pred' | 'err' | 'dis' | 'conf' | 'ortho' | 'blend'
export interface PanelSpec {
  kind: PanelKind
  mode?: string // m1|m2|m3 (blend: also 'gt')
  mode2?: string
}
export interface PanelEnv {
  sha: string
  t: number
  src: string | null
  src2: string | null
}
export class PanelError extends Error {
  kind: 'nosrc' | 'missing' | 'fail'
  constructor(kind: 'nosrc' | 'missing' | 'fail', msg: string) {
    super(msg)
    this.kind = kind
  }
}

export const KIND_LABEL: Record<PanelKind, string> = {
  gt: 'Ground truth',
  pred: 'Prediction',
  err: 'Error map (TP/FP/FN)',
  dis: 'Disagreement',
  conf: 'Confidence',
  ortho: 'Real map (ortho)',
  blend: 'Real map + semantics',
}
export const needsSrc = (k: PanelKind) => k === 'pred' || k === 'err' || k === 'dis' || k === 'conf'

export function parseSpecs(s: string | null, fallback: string): PanelSpec[] {
  const out: PanelSpec[] = []
  for (const part of (s || fallback).split(',')) {
    const [kind, mode, mode2] = part.split(':')
    if (['gt', 'pred', 'err', 'dis', 'conf', 'ortho', 'blend'].includes(kind)) out.push({ kind: kind as PanelKind, mode: mode || undefined, mode2: mode2 || undefined })
  }
  return out.length ? out : parseSpecs(fallback, fallback)
}
export const encodeSpecs = (sp: PanelSpec[]) => sp.map((p) => [p.kind, p.mode ?? '', p.mode2 ?? ''].join(':').replace(/:+$/, '')).join(',')

export function specTitle(sp: PanelSpec): string {
  switch (sp.kind) {
    case 'gt':
      return 'GT'
    case 'pred':
      return `Pred ${sp.mode ?? 'm1'}`
    case 'err':
      return `Error ${sp.mode ?? 'm1'}`
    case 'dis':
      return `Disagree ${sp.mode ?? 'm1'} vs ${sp.mode2 ?? 'm2'}`
    case 'conf':
      return `Confidence ${sp.mode ?? 'm1'}`
    case 'ortho':
      return 'Real map'
    case 'blend':
      return `Real map + ${sp.mode ?? 'gt'}`
  }
}

export interface PanelData {
  gt?: Codes
  pred?: Codes
  pred2?: Codes
  ortho?: Img
  conf?: Codes
  confUrl?: string
  confUrl2?: string
}

async function loadPred(env: PanelEnv, mode: string, srcId: string | null): Promise<Codes> {
  if (!srcId) throw new PanelError('nosrc', 'No prediction source selected')
  try {
    return await loadCodes(predUrl(env.sha, env.t, srcId, mode, 'cls'))
  } catch (e: any) {
    const m = String(e.message ?? e)
    if (m.startsWith('404')) throw new PanelError('missing', `No saved ${mode} prediction for this clip in ${srcId}`)
    throw new PanelError('fail', m)
  }
}
async function wrap<T>(p: Promise<T>): Promise<T> {
  try {
    return await p
  } catch (e: any) {
    if (e instanceof PanelError) throw e
    throw new PanelError('fail', String(e.message ?? e))
  }
}

/** Network + decode only (fills the caches). Used both for display and for prefetching. */
export async function fetchPanel(sp: PanelSpec, env: PanelEnv): Promise<PanelData> {
  const gtU = frameUrl(env.sha, env.t, 'gt.png')
  const mode = sp.mode ?? 'm1'
  switch (sp.kind) {
    case 'gt':
      return { gt: await wrap(loadCodes(gtU)) }
    case 'pred':
      return { pred: await loadPred(env, mode, env.src), confUrl: env.src ? predUrl(env.sha, env.t, env.src, mode, 'conf') : undefined }
    case 'conf': {
      if (!env.src) throw new PanelError('nosrc', 'No prediction source selected')
      const url = predUrl(env.sha, env.t, env.src, mode, 'conf')
      try {
        return { conf: await loadCodes(url), confUrl: url }
      } catch (e: any) {
        const m = String(e.message ?? e)
        throw new PanelError(m.startsWith('404') ? 'missing' : 'fail', m.startsWith('404') ? `No saved ${mode} prediction for this clip in ${env.src}` : m)
      }
    }
    case 'err': {
      const [gt, pred] = await Promise.all([wrap(loadCodes(gtU)), loadPred(env, mode, env.src)])
      return { gt, pred, confUrl: predUrl(env.sha, env.t, env.src!, mode, 'conf') }
    }
    case 'dis': {
      const m2 = sp.mode2 ?? 'm2'
      const [a, b] = await Promise.all([loadPred(env, mode, env.src), loadPred(env, m2, env.src2 ?? env.src)])
      return {
        pred: a,
        pred2: b,
        confUrl: predUrl(env.sha, env.t, env.src!, mode, 'conf'),
        confUrl2: predUrl(env.sha, env.t, (env.src2 ?? env.src)!, m2, 'conf'),
      }
    }
    case 'ortho':
      return { ortho: await wrap(loadOrtho(frameUrl(env.sha, env.t, 'ortho.png'))) }
    case 'blend': {
      const ortho = await wrap(loadOrtho(frameUrl(env.sha, env.t, 'ortho.png')))
      if (mode === 'gt') return { ortho, gt: await wrap(loadCodes(gtU)) }
      return { ortho, pred: await loadPred(env, mode, env.src) }
    }
  }
}

export interface PanelBuild {
  layers: { canvas: HTMLCanvasElement | OffscreenCanvas; alpha: number }[]
  sample: (x: number, y: number) => string[]
  legend: 'sem' | 'err' | 'dis' | 'conf' | 'none'
}

function pool(n: number, cache: HTMLCanvasElement[]) {
  while (cache.length < n) cache.push(document.createElement('canvas'))
  return cache
}

export function buildPanel(sp: PanelSpec, d: PanelData, st: ClassStyle, names: string[], cache: HTMLCanvasElement[], redraw: () => void): PanelBuild {
  const cn = (v: number | null) => (v == null ? 'outside' : v === UNSEEN ? 'unseen' : `${v} ${names[v] ?? ''}`)
  const confAt = (url: string | undefined, x: number, y: number): string => {
    if (!url) return ''
    const c = peekCodes(url)
    if (!c) {
      loadCodes(url).then(redraw, () => undefined)
      return ' conf ...'
    }
    const v = sampleRig(c, x, y)
    return v == null ? '' : ` conf ${(v / 255).toFixed(2)}`
  }
  const P = pool(2, cache)
  const mode = sp.mode ?? 'm1'
  switch (sp.kind) {
    case 'gt':
      return { layers: [{ canvas: colorizeCodes(d.gt!, st, P[0]), alpha: 1 }], legend: 'sem', sample: (x, y) => [`GT ${cn(sampleRig(d.gt!, x, y))}`] }
    case 'pred':
      return { layers: [{ canvas: colorizeCodes(d.pred!, st, P[0]), alpha: 1 }], legend: 'sem', sample: (x, y) => [`${mode} ${cn(sampleRig(d.pred!, x, y))}${confAt(d.confUrl, x, y)}`] }
    case 'conf': {
      const conf = d.conf!
      return { layers: [{ canvas: confMap(conf, P[0]), alpha: 1 }], legend: 'conf', sample: (x, y) => [`${mode} conf ${((sampleRig(conf, x, y) ?? 0) / 255).toFixed(3)}`] }
    }
    case 'err':
      return {
        layers: [{ canvas: errorMap(d.gt!, d.pred!, st, P[0]), alpha: 1 }],
        legend: 'err',
        sample: (x, y) => {
          const g = sampleRig(d.gt!, x, y)
          const p = sampleRig(d.pred!, x, y)
          const verdict = g == null || g === UNSEEN ? 'unseen in GT' : g === p ? 'TP' : 'wrong'
          return [`GT ${cn(g)}`, `${mode} ${cn(p)}${confAt(d.confUrl, x, y)}  [${verdict}]`]
        },
      }
    case 'dis':
      return {
        layers: [{ canvas: disagreeMap(d.pred!, d.pred2!, st, P[0]), alpha: 1 }],
        legend: 'dis',
        sample: (x, y) => [`A ${mode} ${cn(sampleRig(d.pred!, x, y))}${confAt(d.confUrl, x, y)}`, `B ${sp.mode2 ?? 'm2'} ${cn(sampleRig(d.pred2!, x, y))}${confAt(d.confUrl2, x, y)}`],
      }
    case 'ortho':
      return {
        layers: [{ canvas: d.ortho!.canvas, alpha: 1 }],
        legend: 'none',
        sample: (x, y) => {
          const o = d.ortho!
          const u = Math.floor(((30 - y) / 60) * o.w)
          const v = Math.floor(((100 - x) / 100) * o.h)
          if (u < 0 || v < 0 || u >= o.w || v >= o.h) return ['outside']
          const px = o.canvas.getContext('2d')!.getImageData(u, v, 1, 1).data
          return px[3] < 10 ? ['ortho: not observed'] : [`ortho rgb(${px[0]},${px[1]},${px[2]})`]
        },
      }
    case 'blend': {
      const sem = d.gt ?? d.pred!
      return {
        layers: [
          { canvas: d.ortho!.canvas, alpha: 1 },
          { canvas: colorizeCodes(sem, st, P[0]), alpha: 1 },
        ],
        legend: 'sem',
        sample: (x, y) => [`${d.gt ? 'GT' : mode} ${cn(sampleRig(sem, x, y))}`],
      }
    }
  }
}

export const ERR_LEGEND = [
  { c: ERR_COLORS.tp, t: 'TP' },
  { c: ERR_COLORS.fp, t: 'FP' },
  { c: ERR_COLORS.fn, t: 'FN' },
  { c: ERR_COLORS.both, t: 'confusion' },
]

export function prefetchFrame(specs: PanelSpec[], env: PanelEnv) {
  for (const sp of specs) fetchPanel(sp, env).catch(() => undefined)
}

/** True when every raster a panel needs for env.t is already decoded in the caches (used to pace playback). */
export function panelReady(sp: PanelSpec, env: PanelEnv): boolean {
  const mode = sp.mode ?? 'm1'
  const gt = () => !!peekCodes(frameUrl(env.sha, env.t, 'gt.png'))
  const pr = (m: string, src: string | null) => !src || !!peekCodes(predUrl(env.sha, env.t, src, m, 'cls'))
  switch (sp.kind) {
    case 'gt':
      return gt()
    case 'pred':
      return pr(mode, env.src)
    case 'conf':
      return !env.src || !!peekCodes(predUrl(env.sha, env.t, env.src, mode, 'conf'))
    case 'err':
      return gt() && pr(mode, env.src)
    case 'dis':
      return pr(mode, env.src) && pr(sp.mode2 ?? 'm2', env.src2 ?? env.src)
    case 'ortho':
      return !!peekOrtho(frameUrl(env.sha, env.t, 'ortho.png'))
    case 'blend':
      return !!peekOrtho(frameUrl(env.sha, env.t, 'ortho.png')) && (mode === 'gt' ? gt() : pr(mode, env.src))
  }
}
