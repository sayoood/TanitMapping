import { Fragment, ReactNode } from 'react'

/** Small markdown -> React renderer (no dependencies, no innerHTML). Supports headings, paragraphs, lists (two levels),
 *  GFM pipe tables, fenced code, blockquotes, rules and inline code / bold / italic / links. */

export interface Heading {
  level: number
  text: string
  id: string
}

const slug = (s: string) =>
  s
    .toLowerCase()
    .replace(/[`*_]/g, '')
    .replace(/[^a-z0-9À-ɏ]+/g, '-')
    .replace(/^-+|-+$/g, '') || 'section'

const isExternal = (u: string) => /^https?:\/\//i.test(u)
const isSafe = (u: string) => isExternal(u) || /^mailto:/i.test(u) || u.startsWith('#') || u.startsWith('/')

const INLINE = /(`+)([\s\S]+?)\1|\*\*([\s\S]+?)\*\*|__([\s\S]+?)__|\[([^\]]+)\]\(([^)\s]+)(?:\s+"[^"]*")?\)|\*([^*\s][^*]*?)\*|(?<![A-Za-z0-9])_([^_\s][^_]*?)_(?![A-Za-z0-9])/

export function inline(src: string, key = 'i'): ReactNode[] {
  const out: ReactNode[] = []
  let rest = src
  let n = 0
  while (rest) {
    const m = INLINE.exec(rest)
    if (!m) {
      out.push(rest)
      break
    }
    if (m.index > 0) out.push(rest.slice(0, m.index))
    const k = `${key}-${n++}`
    if (m[2] !== undefined) out.push(<code key={k}>{m[2].trim()}</code>)
    else if (m[3] !== undefined || m[4] !== undefined) out.push(<strong key={k}>{inline(m[3] ?? m[4], k)}</strong>)
    else if (m[5] !== undefined) {
      const url = m[6]
      if (!isSafe(url)) out.push(<span key={k}>{inline(m[5], k)}</span>)
      else if (isExternal(url)) out.push(<a key={k} href={url} target="_blank" rel="noreferrer">{inline(m[5], k)}</a>)
      else out.push(<a key={k} href={url}>{inline(m[5], k)}</a>)
    } else out.push(<em key={k}>{inline(m[7] ?? m[8], k)}</em>)
    rest = rest.slice(m.index + m[0].length)
  }
  return out
}

const RE_FENCE = /^\s*(```|~~~)\s*([\w+-]*)\s*$/
const RE_HEAD = /^(#{1,4})\s+(.*?)\s*#*\s*$/
const RE_HR = /^\s{0,3}([-*_])(\s*\1){2,}\s*$/
const RE_LIST = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/
const RE_SEP = /^\s*\|?\s*:?-{1,}:?\s*(\|\s*:?-{1,}:?\s*)*\|?\s*$/

const cells = (line: string) => {
  let s = line.trim()
  if (s.startsWith('|')) s = s.slice(1)
  if (s.endsWith('|') && !s.endsWith('\\|')) s = s.slice(0, -1)
  return s.split(/(?<!\\)\|/).map((c) => c.trim().replace(/\\\|/g, '|'))
}

interface Item {
  text: string
  ordered: boolean
  kids: Item[]
}

export function parse(md: string): { nodes: ReactNode[]; headings: Heading[] } {
  const lines = md.replace(/\r\n?/g, '\n').split('\n')
  const nodes: ReactNode[] = []
  const headings: Heading[] = []
  const used = new Map<string, number>()
  let i = 0
  let k = 0
  const startsBlock = (l: string, next?: string) =>
    RE_FENCE.test(l) || RE_HEAD.test(l) || RE_HR.test(l) || RE_LIST.test(l) || /^\s*>/.test(l) || (l.includes('|') && next !== undefined && RE_SEP.test(next) && next.includes('-'))

  const renderItems = (items: Item[], key: string): ReactNode => {
    const Tag = items[0].ordered ? 'ol' : 'ul'
    return (
      <Tag key={key}>
        {items.map((it, j) => (
          <li key={j}>
            {inline(it.text, `${key}-${j}`)}
            {it.kids.length > 0 && renderItems(it.kids, `${key}-${j}k`)}
          </li>
        ))}
      </Tag>
    )
  }

  while (i < lines.length) {
    const line = lines[i]
    if (!line.trim()) {
      i++
      continue
    }
    const f = RE_FENCE.exec(line)
    if (f) {
      const buf: string[] = []
      i++
      while (i < lines.length && !lines[i].trim().startsWith(f[1])) buf.push(lines[i++])
      i++
      nodes.push(
        <pre key={k++} className="md-pre">
          <code>{buf.join('\n')}</code>
        </pre>,
      )
      continue
    }
    const h = RE_HEAD.exec(line)
    if (h) {
      const level = h[1].length
      let id = slug(h[2])
      const c = used.get(id) ?? 0
      used.set(id, c + 1)
      if (c) id = `${id}-${c}`
      headings.push({ level, text: h[2].replace(/[`*]/g, ''), id })
      const Tag = `h${level}` as 'h1'
      nodes.push(
        <Tag key={k++} id={id}>
          {inline(h[2], `h${k}`)}
        </Tag>,
      )
      i++
      continue
    }
    if (RE_HR.test(line)) {
      nodes.push(<hr key={k++} />)
      i++
      continue
    }
    if (line.includes('|') && i + 1 < lines.length && RE_SEP.test(lines[i + 1]) && lines[i + 1].includes('-')) {
      const head = cells(line)
      const align = cells(lines[i + 1]).map((c) => (c.startsWith(':') && c.endsWith(':') ? 'center' : c.endsWith(':') ? 'right' : undefined))
      i += 2
      const rows: string[][] = []
      while (i < lines.length && lines[i].trim() && lines[i].includes('|')) rows.push(cells(lines[i++]))
      const kk = k++
      nodes.push(
        <div key={kk} className="md-tbl">
          <table>
            <thead>
              <tr>
                {head.map((c, j) => (
                  <th key={j} style={{ textAlign: align[j] }}>
                    {inline(c, `t${kk}h${j}`)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r, a) => (
                <tr key={a}>
                  {head.map((_, j) => (
                    <td key={j} style={{ textAlign: align[j] }}>
                      {inline(r[j] ?? '', `t${kk}r${a}c${j}`)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>,
      )
      continue
    }
    if (/^\s*>/.test(line)) {
      const buf: string[] = []
      while (i < lines.length && /^\s*>/.test(lines[i])) buf.push(lines[i++].replace(/^\s*>\s?/, ''))
      nodes.push(<blockquote key={k++}>{parse(buf.join('\n')).nodes}</blockquote>)
      continue
    }
    if (RE_LIST.test(line)) {
      const top: Item[] = []
      let base = -1
      let last: Item | null = null
      while (i < lines.length) {
        const m = RE_LIST.exec(lines[i])
        if (m) {
          const ind = m[1].replace(/\t/g, '    ').length
          if (base < 0) base = ind
          const it: Item = { text: m[3], ordered: /\d/.test(m[2]), kids: [] }
          if (ind > base && last) last.kids.push(it)
          else {
            top.push(it)
            last = it
          }
          i++
        } else if (lines[i].trim() && /^\s+\S/.test(lines[i]) && (last || top.length)) {
          const tgt = last && last.kids.length ? last.kids[last.kids.length - 1] : last
          if (tgt) tgt.text += ' ' + lines[i].trim()
          i++
        } else break
      }
      nodes.push(renderItems(top, `l${k++}`))
      continue
    }
    const buf: string[] = [line]
    i++
    while (i < lines.length && lines[i].trim() && !startsBlock(lines[i], lines[i + 1])) buf.push(lines[i++])
    nodes.push(<p key={k++}>{buf.map((b, j) => <Fragment key={j}>{j > 0 && ' '}{inline(b.trim(), `p${k}-${j}`)}</Fragment>)}</p>)
  }
  return { nodes, headings }
}

export function Markdown({ text, toc = true }: { text: string; toc?: boolean }) {
  const { nodes, headings } = parse(text)
  const toc23 = headings.filter((h) => h.level === 2 || h.level === 3)
  return (
    <div className="md">
      {toc && toc23.length >= 5 && (
        <nav className="md-toc" aria-label="Contents">
          <div className="sub-h">Contents</div>
          <ul>
            {toc23.map((h) => (
              <li key={h.id} className={h.level === 3 ? 'l3' : ''}>
                <a
                  href={`#${h.id}`}
                  onClick={(e) => {
                    e.preventDefault()
                    document.getElementById(h.id)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
                  }}
                >
                  {h.text}
                </a>
              </li>
            ))}
          </ul>
        </nav>
      )}
      {nodes}
    </div>
  )
}
