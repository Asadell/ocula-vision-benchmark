// src/components/ui/InferenceTimer.jsx
import { useMemo } from 'react'

function getColor(ms) {
  if (ms < 50) return '#10B981'
  if (ms < 200) return '#F59E0B'
  return '#EF4444'
}

function getLabel(ms) {
  if (ms < 50) return '⚡ Real-time'
  if (ms < 200) return '⚡ Fast'
  return '🐢 Slow'
}

export default function InferenceTimer({ ms, showLabel = true }) {
  const color = useMemo(() => getColor(ms), [ms])
  const label = useMemo(() => getLabel(ms), [ms])

  if (ms == null || ms === 0) return null

  return (
    <div className="flex items-center gap-2">
      <span style={{
        fontFamily: 'Space Mono, monospace',
        fontSize: '1.1rem',
        fontWeight: 700,
        color,
        animation: 'countUp 0.3s ease',
        display: 'inline-block',
      }}>
        {Math.round(ms)}ms
      </span>
      {showLabel && (
        <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
          {label}
        </span>
      )}
    </div>
  )
}
