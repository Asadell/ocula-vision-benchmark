// src/pages/GroundingDino.jsx
import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { gdDetect, gdDescribe, gdComplexQuery } from '../lib/api.js'
import ImageUploader from '../components/ui/ImageUploader.jsx'
import AnnotatedImage from '../components/ui/AnnotatedImage.jsx'
import DetectionCard from '../components/ui/DetectionCard.jsx'
import InferenceTimer from '../components/ui/InferenceTimer.jsx'
import ModelTag from '../components/ui/ModelTag.jsx'
import { LoadingSpinner } from '../components/ui/LoadingSpinner.jsx'

const TABS = ['Detect', 'Describe Scene', 'Complex Query ⭐']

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
      <span style={{ fontSize: '2rem' }}>🔬</span>
      Hasil akan muncul di sini
    </div>
  )
}

function DetectTab() {
  const [file, setFile] = useState(null)
  const [prompt, setPrompt] = useState('person . motorcycle . car . hole . stairs')
  const [boxThr, setBoxThr] = useState(0.35)
  const [txtThr, setTxtThr] = useState(0.25)
  const { mutate, data, isPending, error } = useMutation({ mutationFn: gdDetect })

  const run = () => {
    if (!file) return
    const fd = new FormData()
    fd.append('file', file)
    fd.append('prompt', prompt)
    fd.append('box_threshold', boxThr)
    fd.append('text_threshold', txtThr)
    mutate(fd)
  }

  return (
    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.5rem' }}>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
        <InfoBox color="var(--color-gd)">
          💡 Format prompt G-DINO: <code>person . motorcycle . car</code> (pisah titik)
        </InfoBox>
        <ImageUploader file={file} onFile={setFile} />
        <input className="input" value={prompt} onChange={e => setPrompt(e.target.value)} />
        <div className="flex gap-2">
          <div style={{ flex: 1 }}>
            <label style={{ fontSize: '0.75rem', color: 'var(--text-muted)', display: 'block', marginBottom: '3px' }}>Box Threshold</label>
            <input type="number" min="0.1" max="0.9" step="0.05" className="input" value={boxThr} onChange={e => setBoxThr(parseFloat(e.target.value))} />
          </div>
          <div style={{ flex: 1 }}>
            <label style={{ fontSize: '0.75rem', color: 'var(--text-muted)', display: 'block', marginBottom: '3px' }}>Text Threshold</label>
            <input type="number" min="0.1" max="0.9" step="0.05" className="input" value={txtThr} onChange={e => setTxtThr(parseFloat(e.target.value))} />
          </div>
        </div>
        <button className="btn" style={{ background: 'var(--color-gd)', color: 'white' }} onClick={run} disabled={!file || isPending}>
          {isPending ? <LoadingSpinner size={14} color="white" /> : null} {isPending ? 'Mendeteksi...' : 'Detect →'}
        </button>
        {error && <div style={{ color: 'var(--color-critical)', fontSize: '0.8rem' }}>Error: {error.message}</div>}
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
        {data ? (
          <>
            <AnnotatedImage base64={data.image_annotated_base64} model="grounding_dino" inferenceMs={data.inference_time_ms} />
            <div className="flex items-center gap-4">
              <InferenceTimer ms={data.inference_time_ms} />
              <span style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>{data.total_count} objek</span>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', maxHeight: '300px', overflowY: 'auto' }}>
              {data.detections?.map((det, i) => <DetectionCard key={i} det={det} />)}
            </div>
          </>
        ) : <EmptyResult />}
      </div>
    </div>
  )
}

function DescribeTab() {
  const [file, setFile] = useState(null)
  const [customPrompt, setCustomPrompt] = useState('')
  const { mutate, data, isPending, error } = useMutation({ mutationFn: gdDescribe })

  const run = () => {
    if (!file) return
    const fd = new FormData()
    fd.append('file', file)
    if (customPrompt.trim()) fd.append('custom_prompt', customPrompt.trim())
    mutate(fd)
  }

  return (
    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.5rem' }}>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
        <InfoBox color="var(--color-gd)">
          🌍 Mode describe scene — G-DINO analisis semua objek di gambar, Claude generate narasi lengkap.
        </InfoBox>
        <ImageUploader file={file} onFile={setFile} />
        <input className="input" placeholder="Custom prompt (opsional)" value={customPrompt} onChange={e => setCustomPrompt(e.target.value)} />
        <button className="btn" style={{ background: 'var(--color-gd)', color: 'white' }} onClick={run} disabled={!file || isPending}>
          {isPending ? <LoadingSpinner size={14} color="white" /> : '🔊'} Generate Narasi
        </button>
        {error && <div style={{ color: 'var(--color-critical)', fontSize: '0.8rem' }}>Error: {error.message}</div>}
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
        {data ? (
          <>
            {data.scene_narration && (
              <div style={{
                padding: '1rem', borderRadius: '10px',
                background: 'rgba(245, 158, 11, 0.08)', border: '1px solid rgba(245, 158, 11, 0.2)',
              }}>
                <div style={{ fontSize: '0.75rem', color: 'var(--color-gd)', marginBottom: '8px', fontWeight: 600 }}>🔊 Narasi Scene</div>
                <div style={{ fontSize: '0.95rem', color: 'var(--text-primary)', lineHeight: 1.6 }}>{data.scene_narration}</div>
              </div>
            )}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', maxHeight: '280px', overflowY: 'auto' }}>
              {data.detections?.slice(0, 6).map((det, i) => <DetectionCard key={i} det={det} />)}
            </div>
          </>
        ) : <EmptyResult />}
      </div>
    </div>
  )
}

function ComplexQueryTab() {
  const [file, setFile] = useState(null)
  const [query, setQuery] = useState('lubang atau permukaan tidak rata di jalan')
  const { mutate, data, isPending, error } = useMutation({ mutationFn: gdComplexQuery })

  const run = () => {
    if (!file || !query.trim()) return
    const fd = new FormData()
    fd.append('file', file)
    fd.append('query', query.trim())
    mutate(fd)
  }

  const examples = [
    'lubang atau permukaan tidak rata di jalan',
    'orang yang membawa barang besar',
    'kendaraan yang bergerak mendekat',
    'area yang aman untuk berjalan',
  ]

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      <div style={{
        display: 'inline-flex', gap: '6px', alignItems: 'center', width: 'fit-content',
        padding: '5px 12px', borderRadius: '99px',
        background: 'rgba(245, 158, 11, 0.12)', border: '1px solid rgba(245, 158, 11, 0.3)',
        fontSize: '0.78rem', color: 'var(--color-gd)',
      }}>
        ⭐ Showcase Utama — ❌ YOLO-World tidak bisa ini!
      </div>
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.5rem' }}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
          <ImageUploader file={file} onFile={setFile} />
          <div>
            <label style={{ fontSize: '0.8rem', color: 'var(--text-muted)', display: 'block', marginBottom: '4px' }}>Query Kompleks</label>
            <textarea
              className="input" rows={3}
              placeholder="Tulis query deskriptif..."
              value={query}
              onChange={e => setQuery(e.target.value)}
              style={{ resize: 'vertical' }}
            />
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px' }}>
            {examples.map(ex => (
              <button
                key={ex}
                onClick={() => setQuery(ex)}
                style={{
                  padding: '3px 10px', borderRadius: '99px', fontSize: '0.72rem',
                  background: 'var(--bg-elevated)', border: '1px solid var(--border)',
                  color: 'var(--text-muted)', cursor: 'pointer',
                }}
              >
                {ex}
              </button>
            ))}
          </div>
          <button className="btn" style={{ background: 'var(--color-gd)', color: 'white' }} onClick={run} disabled={!file || !query.trim() || isPending}>
            {isPending ? <LoadingSpinner size={14} color="white" /> : '🧠'} {isPending ? 'Memproses...' : 'Run Complex Query'}
          </button>
          {error && <div style={{ color: 'var(--color-critical)', fontSize: '0.8rem' }}>Error: {error.message}</div>}
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
          {data ? (
            <>
              <AnnotatedImage base64={data.image_annotated_base64} model="grounding_dino" inferenceMs={data.inference_ms} />
              <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                Query: <em style={{ color: 'var(--color-gd)' }}>"{data.query}"</em>
              </div>
              <InferenceTimer ms={data.inference_ms} />
              <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', maxHeight: '260px', overflowY: 'auto' }}>
                {data.detections?.map((det, i) => <DetectionCard key={i} det={det} />)}
              </div>
            </>
          ) : <EmptyResult />}
        </div>
      </div>
    </div>
  )
}

export default function GroundingDino() {
  const [tab, setTab] = useState(0)

  return (
    <div className="animate-fade-in" style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      <div>
        <div className="flex items-center gap-3 mb-2">
          <ModelTag model="grounding_dino" />
          <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', fontFamily: 'Space Mono' }}>ECCV 2024</span>
        </div>
        <h1 style={{ fontSize: '1.4rem', marginBottom: '0.3rem' }}>Grounding DINO</h1>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.875rem' }}>Akurasi tertinggi. Bisa memahami kalimat kompleks yang tidak bisa dilakukan YOLO.</p>
      </div>
      <div className="tab-list" style={{ width: 'fit-content' }}>
        {TABS.map((t, i) => (
          <button key={t} className={`tab-btn ${tab === i ? 'active' : ''}`} onClick={() => setTab(i)}>{t}</button>
        ))}
      </div>
      {tab === 0 && <DetectTab />}
      {tab === 1 && <DescribeTab />}
      {tab === 2 && <ComplexQueryTab />}
    </div>
  )
}
