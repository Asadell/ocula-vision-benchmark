// src/pages/Compare.jsx
import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { Zap, Target, MessageSquare, SkipForward } from 'lucide-react'
import { compareAll } from '../lib/api.js'
import { MODEL_META } from '../lib/constants.js'
import ImageUploader from '../components/ui/ImageUploader.jsx'
import AnnotatedImage from '../components/ui/AnnotatedImage.jsx'
import InferenceTimer from '../components/ui/InferenceTimer.jsx'
import DetectionCard from '../components/ui/DetectionCard.jsx'
import { LoadingSpinner } from '../components/ui/LoadingSpinner.jsx'

const MODEL_COLS = ['yolo_world', 'yoloe', 'grounding_dino', 'grounded_sam']

export default function Compare() {
  const [file, setFile] = useState(null)
  const [prompt, setPrompt] = useState('')
  const [confidence, setConfidence] = useState(0.30)
  const [skipSlow, setSkipSlow] = useState(false)
  const [expandedModel, setExpandedModel] = useState(null)

  const { mutate, data, isPending, error } = useMutation({
    mutationFn: (formData) => compareAll(formData),
  })

  const handleCompare = () => {
    if (!file) return
    const fd = new FormData()
    fd.append('file', file)
    fd.append('confidence', confidence)
    fd.append('skip_slow', skipSlow)
    if (prompt.trim()) fd.append('prompt', prompt.trim())
    mutate(fd)
  }

  const results = data?.results || {}
  const summary = data?.summary || {}

  return (
    <div className="animate-fade-in" style={{ display: 'flex', flexDirection: 'column', gap: '2rem' }}>
      <div>
        <h1 style={{ fontSize: '1.5rem', marginBottom: '0.4rem' }}>Compare Semua Model</h1>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.875rem' }}>
          Upload satu gambar → jalankan 4 model sekaligus → bandingkan hasilnya
        </p>
      </div>

      {/* Upload & Controls */}
      <div className="card" style={{ padding: '1.5rem', display: 'flex', flexDirection: 'column', gap: '1rem' }}>
        <ImageUploader label="Upload Gambar untuk Dibandingkan" onFile={setFile} file={file} />

        <div style={{ display: 'grid', gridTemplateColumns: '1fr auto auto', gap: '0.75rem', alignItems: 'end' }}>
          <div>
            <label style={{ fontSize: '0.8rem', color: 'var(--text-muted)', display: 'block', marginBottom: '5px' }}>
              Prompt (opsional, pisah koma)
            </label>
            <input
              className="input"
              placeholder="person, motorcycle, hole, stairs ..."
              value={prompt}
              onChange={e => setPrompt(e.target.value)}
            />
          </div>
          <div>
            <label style={{ fontSize: '0.8rem', color: 'var(--text-muted)', display: 'block', marginBottom: '5px' }}>
              Confidence
            </label>
            <input
              type="number" min="0.05" max="0.95" step="0.05"
              className="input" style={{ width: '90px' }}
              value={confidence}
              onChange={e => setConfidence(parseFloat(e.target.value))}
            />
          </div>
        </div>

        <div className="flex items-center gap-3 flex-wrap">
          <label className="flex items-center gap-2" style={{ cursor: 'pointer', fontSize: '0.85rem', color: 'var(--text-muted)' }}>
            <input
              type="checkbox" checked={skipSlow}
              onChange={e => setSkipSlow(e.target.checked)}
              style={{ accentColor: 'var(--color-yw)' }}
            />
            <SkipForward size={14} /> Skip model lambat (hanya YOLO-World + YOLOE)
          </label>
          <button
            className="btn btn-primary"
            style={{ marginLeft: 'auto', padding: '0.55rem 1.5rem' }}
            onClick={handleCompare}
            disabled={!file || isPending}
          >
            {isPending ? <LoadingSpinner size={16} color="white" /> : '▶'}
            {isPending ? 'Memproses...' : 'Bandingkan Semua'}
          </button>
        </div>

        {error && (
          <div style={{ color: 'var(--color-critical)', fontSize: '0.85rem', padding: '8px 12px', background: '#EF444420', borderRadius: '8px' }}>
            Error: {error.message}
          </div>
        )}
      </div>

      {/* Results Grid */}
      {Object.keys(results).length > 0 && (
        <>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '1rem' }}>
            {MODEL_COLS.map(key => {
              const result = results[key]
              if (!result) return null
              const meta = MODEL_META[key]
              const isExpanded = expandedModel === key

              return (
                <div key={key} className="card" style={{ overflow: 'hidden', borderColor: `${meta.color}30` }}>
                  {/* Model header */}
                  <div style={{
                    padding: '10px 14px', borderBottom: '1px solid var(--border)',
                    background: `${meta.color}0C`,
                    display: 'flex', alignItems: 'center', justifyContent: 'space-between',
                  }}>
                    <div className="flex items-center gap-2">
                      <span style={{ width: '8px', height: '8px', borderRadius: '50%', background: meta.color }} />
                      <span style={{ fontWeight: 700, fontSize: '0.9rem', color: meta.color }}>{meta.name}</span>
                    </div>
                    <span style={{ fontSize: '0.7rem', color: 'var(--text-muted)', fontFamily: 'Space Mono' }}>{meta.paper}</span>
                  </div>

                  {/* Annotated image */}
                  <div style={{ padding: '10px' }}>
                    <AnnotatedImage
                      base64={result.image_annotated_base64}
                      model={key}
                      inferenceMs={result.inference_ms}
                    />
                  </div>

                  {/* Stats */}
                  <div style={{
                    padding: '8px 14px',
                    display: 'flex', alignItems: 'center', justifyContent: 'space-between',
                    borderTop: '1px solid var(--border)',
                  }}>
                    <InferenceTimer ms={result.inference_ms} />
                    <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                      🎯 {result.total_count ?? result.detections?.length ?? 0} objek
                    </span>
                  </div>

                  {/* Detections toggle */}
                  {result.detections?.length > 0 && (
                    <>
                      <button
                        onClick={() => setExpandedModel(isExpanded ? null : key)}
                        style={{
                          width: '100%', padding: '8px', fontSize: '0.78rem',
                          color: 'var(--text-muted)', background: 'transparent',
                          border: 'none', borderTop: '1px solid var(--border)',
                          cursor: 'pointer', transition: 'background 0.15s',
                        }}
                        onMouseEnter={e => e.currentTarget.style.background = 'var(--bg-elevated)'}
                        onMouseLeave={e => e.currentTarget.style.background = 'transparent'}
                      >
                        {isExpanded ? '▲ Sembunyikan' : `▼ Lihat ${result.detections.length} deteksi`}
                      </button>
                      {isExpanded && (
                        <div style={{ padding: '0 10px 10px', display: 'flex', flexDirection: 'column', gap: '6px' }}>
                          {result.detections.slice(0, 6).map((det, i) => (
                            <DetectionCard key={i} det={det} />
                          ))}
                        </div>
                      )}
                    </>
                  )}
                </div>
              )
            })}
          </div>

          {/* Summary Bar */}
          {Object.keys(summary).length > 0 && (
            <div className="card" style={{ padding: '1.25rem' }}>
              <h3 style={{ fontSize: '0.875rem', color: 'var(--text-muted)', marginBottom: '1rem', fontFamily: 'Space Mono' }}>
                // SUMMARY
              </h3>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '1.5rem' }}>
                {summary.fastest_model && (
                  <div>
                    <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>⚡ Tercepat</div>
                    <div style={{ fontWeight: 700, color: MODEL_META[summary.fastest_model]?.color }}>
                      {MODEL_META[summary.fastest_model]?.name} ({summary.fastest_ms?.toFixed(0)}ms)
                    </div>
                  </div>
                )}
                {summary.most_detections_model && (
                  <div>
                    <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>🎯 Terbanyak</div>
                    <div style={{ fontWeight: 700, color: MODEL_META[summary.most_detections_model]?.color }}>
                      {MODEL_META[summary.most_detections_model]?.name} ({summary.most_detections_count} objek)
                    </div>
                  </div>
                )}
              </div>
              {data?.llm_summary && (
                <div style={{
                  marginTop: '1rem', padding: '12px 14px',
                  background: 'rgba(59, 130, 246, 0.08)',
                  borderRadius: '8px', borderLeft: '3px solid var(--color-yw)',
                  fontSize: '0.85rem', color: 'var(--text-muted)', lineHeight: 1.6,
                }}>
                  <div style={{ color: 'var(--color-yw)', fontWeight: 600, marginBottom: '6px', fontSize: '0.78rem' }}>
                    💬 AI Analysis (Claude)
                  </div>
                  {data.llm_summary}
                </div>
              )}
            </div>
          )}
        </>
      )}

      {/* Errors */}
      {data?.errors && Object.keys(data.errors).length > 0 && (
        <div className="card" style={{ padding: '1rem', borderColor: 'rgba(239,68,68,0.3)' }}>
          <div style={{ fontSize: '0.8rem', color: 'var(--color-critical)', marginBottom: '8px', fontWeight: 600 }}>
            Model Errors:
          </div>
          {Object.entries(data.errors).map(([k, v]) => (
            <div key={k} style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: '4px' }}>
              <span style={{ color: MODEL_META[k]?.color }}>{MODEL_META[k]?.name}</span>: {v}
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
