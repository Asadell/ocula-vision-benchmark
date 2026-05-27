// src/components/ui/ModelTag.jsx
import { MODEL_META } from '../../lib/constants.js'

export default function ModelTag({ model, small = false }) {
  const meta = MODEL_META[model] || MODEL_META.yolo_world
  return (
    <span style={{
      display: 'inline-flex',
      alignItems: 'center',
      gap: '5px',
      padding: small ? '2px 8px' : '3px 10px',
      borderRadius: '99px',
      fontSize: small ? '0.7rem' : '0.75rem',
      fontWeight: 600,
      color: meta.color,
      background: `${meta.color}18`,
      border: `1px solid ${meta.color}40`,
      whiteSpace: 'nowrap',
    }}>
      <span style={{
        width: small ? '5px' : '6px',
        height: small ? '5px' : '6px',
        borderRadius: '50%',
        background: meta.color,
        flexShrink: 0,
      }} />
      {meta.name}
    </span>
  )
}
