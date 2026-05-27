// src/components/ui/ImageUploader.jsx
import { useState, useCallback } from 'react'
import { Upload, X, Image } from 'lucide-react'

export default function ImageUploader({ label = 'Upload Gambar', onFile, accept = 'image/*', file = null }) {
  const [dragging, setDragging] = useState(false)

  const handleDrop = useCallback((e) => {
    e.preventDefault()
    setDragging(false)
    const f = e.dataTransfer.files[0]
    if (f) onFile(f)
  }, [onFile])

  const handleChange = (e) => {
    const f = e.target.files[0]
    if (f) onFile(f)
  }

  const preview = file ? URL.createObjectURL(file) : null

  return (
    <div style={{ position: 'relative' }}>
      {file ? (
        <div className="card-elevated" style={{ position: 'relative', overflow: 'hidden', borderRadius: '10px' }}>
          <img
            src={preview}
            alt="preview"
            style={{ width: '100%', maxHeight: '280px', objectFit: 'contain', display: 'block' }}
          />
          <div style={{
            position: 'absolute', top: '8px', right: '8px',
            display: 'flex', gap: '6px',
          }}>
            <button
              onClick={() => onFile(null)}
              className="btn"
              style={{ padding: '4px 8px', background: 'rgba(10,14,26,0.85)', border: '1px solid var(--border)' }}
            >
              <X size={14} /> Hapus
            </button>
          </div>
          <div style={{
            padding: '6px 10px', fontSize: '0.75rem',
            color: 'var(--text-muted)', borderTop: '1px solid var(--border)',
          }}>
            <Image size={12} style={{ display: 'inline', marginRight: '4px' }} />
            {file.name} ({(file.size / 1024).toFixed(0)} KB)
          </div>
        </div>
      ) : (
        <label
          onDrop={handleDrop}
          onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
          onDragLeave={() => setDragging(false)}
          style={{
            display: 'flex', flexDirection: 'column', alignItems: 'center',
            justifyContent: 'center', gap: '10px',
            padding: '2.5rem 1.5rem', cursor: 'pointer',
            border: `2px dashed ${dragging ? 'var(--color-yw)' : 'var(--border)'}`,
            borderRadius: '12px',
            background: dragging ? 'rgba(59, 130, 246, 0.06)' : 'var(--bg-elevated)',
            transition: 'all 0.2s',
          }}
        >
          <Upload size={28} style={{ color: dragging ? 'var(--color-yw)' : 'var(--text-muted)' }} />
          <div style={{ textAlign: 'center' }}>
            <div style={{ color: 'var(--text-primary)', fontWeight: 500, fontSize: '0.9rem' }}>{label}</div>
            <div style={{ color: 'var(--text-muted)', fontSize: '0.78rem', marginTop: '2px' }}>
              Drag & drop atau klik untuk pilih
            </div>
          </div>
          <input type="file" accept={accept} onChange={handleChange} style={{ display: 'none' }} />
        </label>
      )}
    </div>
  )
}
