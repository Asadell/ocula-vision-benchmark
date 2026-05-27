// src/components/ui/DetectionCard.jsx
import Badge from './Badge.jsx'

export default function DetectionCard({ det }) {
  const {
    label_id, label_en, confidence, distance_meter,
    direction, danger_level, mask_info, sam_iou, tts_message,
  } = det

  return (
    <div className="card-elevated animate-fade-in" style={{ padding: '10px 14px' }}>
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <Badge level={danger_level} small />
          <span style={{ fontWeight: 600, color: 'var(--text-primary)', fontSize: '0.9rem', whiteSpace: 'nowrap' }}>
            {label_id}
          </span>
          {label_en && label_en !== label_id && (
            <span style={{ fontSize: '0.7rem', color: 'var(--text-muted)' }}>({label_en})</span>
          )}
        </div>
        <span style={{ fontFamily: 'Space Mono', fontSize: '0.75rem', color: 'var(--text-muted)', flexShrink: 0 }}>
          {confidence != null ? `${(confidence * 100).toFixed(0)}%` : ''}
        </span>
      </div>

      {/* Distance & direction */}
      <div className="flex items-center gap-4 mt-2" style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
        {distance_meter != null && (
          <span>📍 <strong style={{ color: 'var(--text-primary)' }}>{distance_meter.toFixed(1)}m</strong></span>
        )}
        {direction && (
          <span>↗ <strong style={{ color: 'var(--text-primary)' }}>{direction}</strong></span>
        )}
      </div>

      {/* Confidence bar */}
      {confidence != null && (
        <div style={{
          marginTop: '8px', height: '3px',
          background: 'var(--bg-base)', borderRadius: '99px', overflow: 'hidden',
        }}>
          <div style={{
            height: '100%', borderRadius: '99px',
            width: `${confidence * 100}%`,
            background: danger_level === 'critical' ? 'var(--color-critical)'
              : danger_level === 'warning' ? 'var(--color-warning)' : 'var(--color-info)',
            transition: 'width 0.4s ease',
          }} />
        </div>
      )}

      {/* Mask info */}
      {mask_info && (
        <div style={{ marginTop: '6px', fontSize: '0.75rem', color: 'var(--text-muted)' }}>
          🎭 Mask: <strong style={{ color: '#A78BFA' }}>{mask_info.area_percentage?.toFixed(2)}%</strong> area
        </div>
      )}

      {/* SAM IoU */}
      {sam_iou != null && (
        <div style={{ marginTop: '4px', fontSize: '0.75rem', color: 'var(--text-muted)' }}>
          🎯 SAM IoU: <strong style={{ color: 'var(--color-gs)' }}>{(sam_iou * 100).toFixed(1)}%</strong>
        </div>
      )}

      {/* TTS message */}
      {tts_message && (
        <div style={{
          marginTop: '8px', padding: '5px 8px',
          background: 'rgba(59, 130, 246, 0.08)',
          borderRadius: '6px', borderLeft: '2px solid var(--color-yw)',
          fontSize: '0.75rem', color: 'var(--text-muted)',
          fontStyle: 'italic',
        }}>
          🔊 "{tts_message}"
        </div>
      )}
    </div>
  )
}
