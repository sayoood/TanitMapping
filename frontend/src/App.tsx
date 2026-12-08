import { Component, ReactNode, Suspense, lazy, useState } from 'react'
import { NavLink, Navigate, Route, Routes } from 'react-router-dom'
import { useApp } from './state'
import { Icon, Loading, Toasts } from './ui'

const Dashboard = lazy(() => import('./pages/Dashboard'))
const Explorer = lazy(() => import('./pages/Explorer'))
const Replay = lazy(() => import('./pages/Replay'))
const WorldMap = lazy(() => import('./pages/WorldMap'))
const Compare = lazy(() => import('./pages/Compare'))
const Evaluation = lazy(() => import('./pages/Evaluation'))
const Labeling = lazy(() => import('./pages/Labeling'))
const Pipelines = lazy(() => import('./pages/Pipelines'))
const AgnosticLab = lazy(() => import('./pages/AgnosticLab'))
const Docs = lazy(() => import('./pages/Docs'))
const Media = lazy(() => import('./pages/Media'))

const NAV: [string, string, string][] = [
  ['/', 'Dashboard', 'dashboard'],
  ['/docs', 'Docs & Report', 'docs'],
  ['/explorer', 'Explorer', 'explorer'],
  ['/replay', 'Replay', 'replay'],
  ['/world', 'World Map', 'world'],
  ['/compare', 'Compare', 'compare'],
  ['/evaluation', 'Evaluation', 'eval'],
  ['/labels', 'Labeling', 'label'],
  ['/pipelines', 'Pipelines', 'pipelines'],
  ['/lab', 'Agnostic Lab', 'lab'],
  ['/media', 'Media', 'media'],
]

class Boundary extends Component<{ children: ReactNode }, { err: Error | null }> {
  state = { err: null as Error | null }
  static getDerivedStateFromError(err: Error) {
    return { err }
  }
  componentDidCatch(err: Error) {
    // a new build replaced the hashed chunks while this tab was open: reload once to pick up the new index.html
    if (/dynamically imported module|Importing a module script failed/i.test(err.message) && !sessionStorage.getItem('tm.reloaded')) {
      sessionStorage.setItem('tm.reloaded', '1')
      location.reload()
    }
  }
  render() {
    if (this.state.err)
      return (
        <div className="page">
          <div className="errbox">
            <span>Something went wrong on this page: {this.state.err.message}</span>
            <button className="btn sm" onClick={() => this.setState({ err: null })}>
              Retry
            </button>
          </div>
        </div>
      )
    return this.props.children
  }
}

setTimeout(() => sessionStorage.removeItem('tm.reloaded'), 5000)

export default function App() {
  const { metaError } = useApp()
  const [collapsed, setCollapsed] = useState(() => localStorage.getItem('tm.nav') === '1')
  return (
    <div className={`app ${collapsed ? 'nav-c' : ''}`}>
      <nav className="nav">
        <div className="brand" title="TanitMapping - Mapping Tool">
          <svg width="26" height="26" viewBox="0 0 32 32">
            <rect width="32" height="32" rx="7" fill="#161b24" />
            <path d="M16 5 L24 27 L16 22 L8 27 Z" fill="#4f8cff" />
          </svg>
          <span>
            Tanit<b>Mapping</b>
            <small>Mapping Tool</small>
          </span>
        </div>
        {NAV.map(([to, label, icon]) => (
          <NavLink key={to} to={to} end={to === '/'} className={({ isActive }) => `nav-i ${isActive ? 'on' : ''}`} title={label}>
            <Icon name={icon} />
            <span>{label}</span>
          </NavLink>
        ))}
        <span className="grow" />
        <button
          className="nav-i collapse"
          onClick={() => {
            localStorage.setItem('tm.nav', collapsed ? '0' : '1')
            setCollapsed(!collapsed)
          }}
          title="Collapse navigation"
        >
          <span>{collapsed ? '\u00BB' : '\u00AB'}</span>
          <span>Collapse</span>
        </button>
      </nav>
      <main className="main">
        {metaError && <div className="errbox" style={{ margin: 12 }}>Server unreachable: {metaError}</div>}
        <Boundary>
          <Suspense fallback={<Loading />}>
            <Routes>
              <Route path="/" element={<Dashboard />} />
              <Route path="/docs" element={<Docs />} />
              <Route path="/explorer" element={<Explorer />} />
              <Route path="/replay" element={<Replay />} />
              <Route path="/replay/:sha" element={<Replay />} />
              <Route path="/world" element={<WorldMap />} />
              <Route path="/world/:sha" element={<WorldMap />} />
              <Route path="/compare" element={<Compare />} />
              <Route path="/evaluation" element={<Evaluation />} />
              <Route path="/labels" element={<Labeling />} />
              <Route path="/pipelines" element={<Pipelines />} />
              <Route path="/lab" element={<AgnosticLab />} />
              <Route path="/media" element={<Media />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </Suspense>
        </Boundary>
      </main>
      <Toasts />
    </div>
  )
}
