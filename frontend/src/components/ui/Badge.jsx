// src/components/ui/Badge.jsx
import { DANGER_META } from '../../lib/constants.js'

export default function Badge({ level = 'info', small = false }) {
  const meta = DANGER_META[level] || DANGER_META.info
  return (
    <span style={{
      display: 'inline-flex',
      alignItems: 'center',
      gap: '4px',
      padding: small ? '2px 7px' : '3px 10px',
      borderRadius: '99px',
      fontSize: small ? '0.7rem' : '0.75rem',
      fontWeight: 600,
      fontFamily: 'Space Mono, monospace',
      color: meta.color,
      background: `${meta.color}20`,
      border: `1px solid ${meta.color}40`,
      letterSpacing: '0.03em',
      whiteSpace: 'nowrap',
    }}>
      <span>{meta.dot}</span>
      {meta.label}
    </span>
  )
}
