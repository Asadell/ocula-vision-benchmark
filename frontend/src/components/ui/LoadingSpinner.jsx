// src/components/ui/LoadingSpinner.jsx
export function LoadingSpinner({ size = 24, color = 'var(--color-yw)' }) {
  return (
    <div style={{
      width: size,
      height: size,
      border: `2px solid ${color}30`,
      borderTopColor: color,
      borderRadius: '50%',
      animation: 'spin 0.8s linear infinite',
      flexShrink: 0,
    }} />
  )
}

export function LoadingOverlay({ text = 'Memproses...' }) {
  return (
    <div className="flex flex-col items-center justify-center gap-3 py-12">
      <LoadingSpinner size={36} />
      <span style={{ color: 'var(--text-muted)', fontSize: '0.875rem' }}>{text}</span>
    </div>
  )
}

export function SkeletonBlock({ height = 120 }) {
  return (
    <div className="skeleton" style={{ height, width: '100%' }} />
  )
}
