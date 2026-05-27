// src/components/ui/AnnotatedImage.jsx
import { useState } from 'react'
import { Maximize2, X } from 'lucide-react'
import ModelTag from './ModelTag.jsx'
import InferenceTimer from './InferenceTimer.jsx'

export default function AnnotatedImage({ base64, model, inferenceMs, alt = 'Annotated' }) {
  const [modal, setModal] = useState(false)

  if (!base64) return null

  const src = base64.startsWith('data:') ? base64 : `data:image/jpeg;base64,${base64}`

  return (
    <>
      <div
        className="card-elevated"
        style={{ position: 'relative', overflow: 'hidden', cursor: 'zoom-in', borderRadius: '10px' }}
        onClick={() => setModal(true)}
      >
        <img src={src} alt={alt} style={{ width: '100%', display: 'block', objectFit: 'contain', maxHeight: '300px' }} />
        <button
          style={{
            position: 'absolute', top: '8px', right: '8px',
            background: 'rgba(10,14,26,0.8)', border: '1px solid var(--border)',
            borderRadius: '6px', padding: '4px', cursor: 'pointer', color: 'var(--text-muted)',
            display: 'flex', alignItems: 'center',
          }}
          onClick={(e) => { e.stopPropagation(); setModal(true) }}
        >
          <Maximize2 size={14} />
        </button>
        {/* Badge info */}
        <div style={{
          position: 'absolute', bottom: '8px', left: '8px',
          display: 'flex', gap: '6px', alignItems: 'center',
        }}>
          {model && <ModelTag model={model} small />}
          {inferenceMs != null && (
            <span style={{
              background: 'rgba(10,14,26,0.85)', border: '1px solid var(--border)',
              borderRadius: '6px', padding: '2px 8px', fontSize: '0.72rem',
              fontFamily: 'Space Mono', color: 'var(--text-muted)',
            }}>
              {Math.round(inferenceMs)}ms
            </span>
          )}
        </div>
      </div>

      {/* Modal */}
      {modal && (
        <div
          style={{
            position: 'fixed', inset: 0, zIndex: 999,
            background: 'rgba(0,0,0,0.88)',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
            padding: '1.5rem',
          }}
          className="animate-fade-in-fast"
          onClick={() => setModal(false)}
        >
          <div onClick={e => e.stopPropagation()} style={{ maxWidth: '90vw', maxHeight: '90vh', position: 'relative' }}>
            <img src={src} alt={alt} style={{ maxWidth: '100%', maxHeight: '85vh', objectFit: 'contain', borderRadius: '10px' }} />
            <button
              onClick={() => setModal(false)}
              style={{
                position: 'absolute', top: '-12px', right: '-12px',
                background: 'var(--bg-elevated)', border: '1px solid var(--border)',
                borderRadius: '50%', width: '32px', height: '32px',
                cursor: 'pointer', color: 'var(--text-primary)',
                display: 'flex', alignItems: 'center', justifyContent: 'center',
              }}
            >
              <X size={16} />
            </button>
          </div>
        </div>
      )}
    </>
  )
}
