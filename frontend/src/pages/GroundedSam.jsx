// src/pages/GroundedSam.jsx
import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { gsamAnalyze, gsamSafePath } from '../lib/api.js'
import ImageUploader from '../components/ui/ImageUploader.jsx'
import AnnotatedImage from '../components/ui/AnnotatedImage.jsx'
import DetectionCard from '../components/ui/DetectionCard.jsx'
import InferenceTimer from '../components/ui/InferenceTimer.jsx'
import ModelTag from '../components/ui/ModelTag.jsx'
import { LoadingSpinner } from '../components/ui/LoadingSpinner.jsx'

const TABS = ['Analyze Hazards', 'Safe Path', 'Hazard Map']

function InfoBox({ children, color }) {
  return (
    <div style={{
      padding: '10px 14px', borderRadius: '8px',
      background: `${color}12`, border: `1px solid ${color}30`,
      fontSize: '0.82rem', color: 'var(--text-muted)', lineHeight: 1.5,
      borderLeft: `3px solid ${color}`,
    }}>
      {children}
    </div>
  )
}

function EmptyResult() {
  return (
    <div style={{
      display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center',
      padding: '3rem', color: 'var(--text-muted)', fontSize: '0.875rem', gap: '8px',
      border: '1px dashed var(--border)', borderRadius: '10px',
    }}>
      <span style={{ fontSize: '2rem' }}>🗺️</span>
      Hasil akan muncul di sini
    </div>
  )
}

function AnalyzeTab() {
  const [file, setFile] = useState(null)
  const [prompt, setPrompt] = useState('')
  const { mutate, data, isPending, error } = useMutation({
    mutationFn: (fd) => gsamAnalyze(fd),
  })

  const run = () => {
    if (!file) return
    const fd = new FormData()
    fd.append('file', file)
    fd.append('include_hazard_map', 'true')
    if (prompt.trim()) fd.append('prompt', prompt.trim())
    mutate(fd)
  }

  return (
    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.5rem' }}>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
        <InfoBox color="var(--color-gs)">
          ⏱️ <strong>~300-500ms per frame.</strong> Grounded-SAM = Grounding DINO + SAM pixel-perfect segmentation.
        </InfoBox>
        <ImageUploader file={file} onFile={setFile} />
        <input className="input" placeholder="Prompt opsional (default: navigasi Ocula)" value={prompt} onChange={e => setPrompt(e.target.value)} />
        <button className="btn" style={{ background: 'var(--color-gs)', color: 'white' }} onClick={run} disabled={!file || isPending}>
          {isPending ? <LoadingSpinner size={14} color="white" /> : '🔍'} {isPending ? 'Menganalisis (~300ms)...' : 'Analyze Hazards'}
        </button>
        {error && <div style={{ color: 'var(--color-critical)', fontSize: '0.8rem' }}>Error: {error.message}</div>}
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
        {data ? (
          <>
            <AnnotatedImage base64={data.image_annotated_base64 || data.hazard_map_base64} model="grounded_sam" inferenceMs={data.inference_ms} />
            <InferenceTimer ms={data.inference_ms} />
            {data.narration && (
              <div style={{
                padding: '10px 14px', borderRadius: '8px',
                background: 'rgba(239,68,68,0.08)', border: '1px solid rgba(239,68,68,0.2)',
                fontSize: '0.875rem', color: 'var(--text-primary)', lineHeight: 1.6,
              }}>
                🔊 {data.narration}
              </div>
            )}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', maxHeight: '280px', overflowY: 'auto' }}>
              {data.detections?.map((det, i) => <DetectionCard key={i} det={det} />)}
            </div>
          </>
        ) : <EmptyResult />}
      </div>
    </div>
  )
}

function SafePathTab() {
  const [file, setFile] = useState(null)
  const { mutate, data, isPending, error } = useMutation({ mutationFn: gsamSafePath })

  const run = () => {
    if (!file) return
    const fd = new FormData()
    fd.append('file', file)
    mutate(fd)
  }

  const directionMap = {
    kiri: { label: 'Kiri', arrow: '←', idx: 0 },
    depan: { label: 'Depan', arrow: '↑', idx: 1 },
    kanan: { label: 'Kanan', arrow: '→', idx: 2 },
  }

  const safeDir = data?.direction || 'depan'
  const isAvailable = data?.safe_path_available

  return (
    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.5rem' }}>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
        <InfoBox color="var(--color-gs)">
          🛤️ Analisis jalur aman berdasarkan pixel-level segmentation. Output: rekomendasi arah untuk tunanetra.
        </InfoBox>
        <ImageUploader file={file} onFile={setFile} />
        <button className="btn" style={{ background: 'var(--color-gs)', color: 'white' }} onClick={run} disabled={!file || isPending}>
          {isPending ? <LoadingSpinner size={14} color="white" /> : '🧭'} {isPending ? 'Menganalisis...' : 'Cari Jalur Aman'}
        </button>
        {error && <div style={{ color: 'var(--color-critical)', fontSize: '0.8rem' }}>Error: {error.message}</div>}
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
        {data ? (
          <>
            {/* Direction visualization */}
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: '8px' }}>
              {['kiri', 'depan', 'kanan'].map(dir => {
                const d = directionMap[dir]
                const isSelected = dir === safeDir && isAvailable
                return (
                  <div key={dir} style={{
                    padding: '1rem', borderRadius: '10px', textAlign: 'center',
                    background: isSelected ? 'rgba(16,185,129,0.15)' : 'var(--bg-elevated)',
                    border: `2px solid ${isSelected ? 'var(--color-info)' : 'var(--border)'}`,
                    transition: 'all 0.2s',
                  }}>
                    <div style={{ fontSize: '1.5rem', marginBottom: '4px' }}>{d.arrow}</div>
                    <div style={{ fontSize: '0.8rem', fontWeight: 600, color: isSelected ? 'var(--color-info)' : 'var(--text-muted)' }}>
                      {d.label}
                    </div>
                    {isSelected && <div style={{ fontSize: '0.65rem', color: 'var(--color-info)', marginTop: '2px' }}>AMAN</div>}
                  </div>
                )
              })}
            </div>

            {/* TTS message */}
            {data.tts_message && (
              <div style={{
                padding: '12px 14px', borderRadius: '10px',
                background: isAvailable ? 'rgba(16,185,129,0.1)' : 'rgba(239,68,68,0.1)',
                border: `1px solid ${isAvailable ? 'rgba(16,185,129,0.3)' : 'rgba(239,68,68,0.3)'}`,
                fontSize: '1rem', color: 'var(--text-primary)', lineHeight: 1.5,
              }}>
                🔊 {data.tts_message}
              </div>
            )}
            <InferenceTimer ms={data.inference_ms} />
          </>
        ) : <EmptyResult />}
      </div>
    </div>
  )
}

function HazardMapTab() {
  const [file, setFile] = useState(null)
  const { mutate, data, isPending, error } = useMutation({
    mutationFn: (fd) => gsamAnalyze(fd),
  })

  const run = () => {
    if (!file) return
    const fd = new FormData()
    fd.append('file', file)
    fd.append('include_hazard_map', 'true')
    mutate(fd)
  }

  return (
    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.5rem' }}>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
        <InfoBox color="var(--color-gs)">
          🗺️ Hazard Map = overlay visual merah di area berbahaya. Berguna untuk analisis post-hoc.
        </InfoBox>
        <ImageUploader file={file} onFile={setFile} />
        <button className="btn" style={{ background: 'var(--color-gs)', color: 'white' }} onClick={run} disabled={!file || isPending}>
          {isPending ? <LoadingSpinner size={14} color="white" /> : '🗺️'} {isPending ? 'Membuat Hazard Map...' : 'Generate Hazard Map'}
        </button>
        {error && <div style={{ color: 'var(--color-critical)', fontSize: '0.8rem' }}>Error: {error.message}</div>}
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
        {data ? (
          <>
            <AnnotatedImage base64={data.hazard_map_base64} model="grounded_sam" inferenceMs={data.inference_ms} />
            <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
              Merah = zona bahaya | Transparan = area aman
            </div>
            {data.safe_path_direction && (
              <div style={{ fontSize: '0.9rem', color: 'var(--color-info)', fontWeight: 600 }}>
                ✅ Jalur aman: {data.safe_path_direction}
              </div>
            )}
            {data.narration && (
              <div style={{ fontSize: '0.85rem', color: 'var(--text-muted)', fontStyle: 'italic' }}>
                🔊 "{data.narration}"
              </div>
            )}
          </>
        ) : <EmptyResult />}
      </div>
    </div>
  )
}

export default function GroundedSam() {
  const [tab, setTab] = useState(0)

  return (
    <div className="animate-fade-in" style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      <div>
        <div className="flex items-center gap-3 mb-2">
          <ModelTag model="grounded_sam" />
          <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', fontFamily: 'Space Mono' }}>arXiv 2024</span>
        </div>
        <h1 style={{ fontSize: '1.4rem', marginBottom: '0.3rem' }}>Grounded-SAM</h1>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.875rem' }}>
          Segmentasi pixel-perfect. Paling lambat tapi paling akurat untuk analisis area bahaya.
        </p>
      </div>
      <div className="tab-list" style={{ width: 'fit-content' }}>
        {TABS.map((t, i) => (
          <button key={t} className={`tab-btn ${tab === i ? 'active' : ''}`} onClick={() => setTab(i)}>{t}</button>
        ))}
      </div>
      {tab === 0 && <AnalyzeTab />}
      {tab === 1 && <SafePathTab />}
      {tab === 2 && <HazardMapTab />}
    </div>
  )
}
