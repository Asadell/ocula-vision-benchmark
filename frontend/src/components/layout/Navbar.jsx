// src/components/layout/Navbar.jsx
import { useState, useEffect } from 'react'
import { NavLink } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { ChevronDown, Wifi, WifiOff, Eye } from 'lucide-react'
import { getHealth } from '../../lib/api.js'
import { MODEL_META } from '../../lib/constants.js'

const MODEL_LINKS = [
  { key: 'yolo_world', ...MODEL_META.yolo_world },
  { key: 'yoloe', ...MODEL_META.yoloe },
  { key: 'grounding_dino', ...MODEL_META.grounding_dino },
  { key: 'grounded_sam', ...MODEL_META.grounded_sam },
]

export default function Navbar() {
  const [modelsOpen, setModelsOpen] = useState(false)

  const { data: health } = useQuery({
    queryKey: ['health'],
    queryFn: getHealth,
    refetchInterval: 10_000,
    retry: false,
  })

  const isOnline = !!health?.status

  // Close dropdown on outside click
  useEffect(() => {
    const handler = (e) => {
      if (!e.target.closest('.models-dropdown')) setModelsOpen(false)
    }
    document.addEventListener('mousedown', handler)
    return () => document.removeEventListener('mousedown', handler)
  }, [])

  return (
    <nav className="fixed top-0 left-0 right-0 z-50" style={{
      background: 'rgba(10, 14, 26, 0.75)',
      backdropFilter: 'blur(16px)',
      WebkitBackdropFilter: 'blur(16px)',
      borderBottom: '1px solid rgba(255, 255, 255, 0.08)',
      height: '60px',
    }}>
      <div style={{
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        height: '100%',
        maxWidth: '1280px',
        margin: '0 auto',
        padding: '0 2rem',
      }}>
        {/* Logo */}
        <NavLink to="/" className="flex items-center gap-2 no-underline">
          <Eye size={18} style={{ color: 'var(--color-yw)' }} />
          <span style={{ fontFamily: 'Space Mono', fontWeight: 700, color: 'var(--text-primary)', fontSize: '0.9rem' }}>
            OCULA
          </span>
          <span style={{ fontFamily: 'Space Mono', color: 'var(--text-muted)', fontSize: '0.9rem' }}>
            VISION
          </span>
        </NavLink>

        {/* Nav Links */}
        <div className="flex items-center gap-1">
          <NavItem to="/">Home</NavItem>
          <NavItem to="/compare">Compare</NavItem>

          {/* Models dropdown */}
          <div className="relative models-dropdown">
            <button
              onClick={() => setModelsOpen(v => !v)}
              className="flex items-center gap-1 btn btn-ghost"
              style={{ fontSize: '0.875rem', padding: '0.35rem 0.75rem' }}
            >
              Models <ChevronDown size={14} style={{ transition: 'transform 0.2s', transform: modelsOpen ? 'rotate(180deg)' : 'none' }} />
            </button>

            {modelsOpen && (
              <div className="animate-fade-in-fast absolute top-full mt-1 right-0 card" style={{
                minWidth: '200px', padding: '6px', zIndex: 100,
              }}>
                {MODEL_LINKS.map(m => (
                  <NavLink
                    key={m.key}
                    to={m.route}
                    onClick={() => setModelsOpen(false)}
                    style={({ isActive }) => ({
                      display: 'flex', alignItems: 'center', gap: '10px',
                      padding: '8px 12px', borderRadius: '7px',
                      textDecoration: 'none',
                      color: isActive ? m.color : 'var(--text-primary)',
                      background: isActive ? `${m.color}18` : 'transparent',
                      fontSize: '0.875rem',
                      transition: 'all 0.15s',
                    })}
                    className="hover:bg-white/5"
                  >
                    <span style={{
                      width: '8px', height: '8px', borderRadius: '50%',
                      background: m.color, flexShrink: 0,
                    }} />
                    <div>
                      <div style={{ fontWeight: 500 }}>{m.name}</div>
                      <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)' }}>{m.paper}</div>
                    </div>
                  </NavLink>
                ))}
              </div>
            )}
          </div>

          <NavItem to="/stream">Stream</NavItem>
        </div>

        {/* Backend status */}
        <div className="flex items-center gap-2" style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
          {isOnline ? (
            <>
              <span style={{
                width: '7px', height: '7px', borderRadius: '50%',
                background: '#10B981',
                boxShadow: '0 0 6px #10B981',
                animation: 'pulseGlow 2s ease-in-out infinite',
              }} />
              <span style={{ color: '#10B981' }}>Backend Online</span>
            </>
          ) : (
            <>
              <span style={{
                width: '7px', height: '7px', borderRadius: '50%',
                background: '#EF4444',
              }} />
              <span style={{ color: '#EF4444' }}>Offline</span>
            </>
          )}
        </div>
      </div>
    </nav>
  )
}

function NavItem({ to, children }) {
  return (
    <NavLink
      to={to}
      style={({ isActive }) => ({
        padding: '0.35rem 0.75rem',
        borderRadius: '7px',
        textDecoration: 'none',
        fontSize: '0.875rem',
        fontWeight: 500,
        color: isActive ? 'var(--text-primary)' : 'var(--text-muted)',
        background: isActive ? 'var(--bg-elevated)' : 'transparent',
        transition: 'all 0.15s',
      })}
    >
      {children}
    </NavLink>
  )
}
