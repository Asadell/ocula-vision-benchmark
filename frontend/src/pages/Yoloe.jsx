// src/pages/Yoloe.jsx
import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { yoloeDetect, yoloePromptFree, yoloeVisualPrompt } from '../lib/api.js'
import ImageUploader from '../components/ui/ImageUploader.jsx'
import AnnotatedImage from '../components/ui/AnnotatedImage.jsx'
import DetectionCard from '../components/ui/DetectionCard.jsx'
import InferenceTimer from '../components/ui/InferenceTimer.jsx'
import ModelTag from '../components/ui/ModelTag.jsx'
import { LoadingSpinner } from '../components/ui/LoadingSpinner.jsx'
import WebcamCapture from '../components/ui/WebcamCapture.jsx'

const TABS = ['Text + Mask', 'Prompt-Free ⭐', 'Visual Prompt (SAVPE)']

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
      Hasil deteksi akan muncul di sini
    </div>
  )
}

// ─── Tab 1: Text Prompt + Segmentation ────────────────────────────────────────
function TextMaskTab() {
  const [inputMode, setInputMode] = useState('upload') // 'upload' | 'webcam'
  const [file, setFile] = useState(null)
  const [prompt, setPrompt] = useState('')
  const [confidence, setConfidence] = useState(0.30)
  const { mutate, data, isPending, error } = useMutation({ mutationFn: yoloeDetect })

  const run = (fileToRun) => {
    const f = fileToRun || file
    if (!f) return
    const fd = new FormData()
    fd.append('file', f)
    fd.append('confidence', confidence)
    if (prompt.trim()) fd.append('prompt', prompt.trim())
    mutate(fd)
  }

  return (
    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.5rem' }}>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
        <InfoBox color="var(--color-ye)">
          💡 YOLOE memberikan info <strong>mask area %</strong> — tahu seberapa besar lubang/rintangan
        </InfoBox>

        {/* Input Mode Toggle */}
        <div style={{ display: 'flex', gap: '6px' }}>
          {['upload', 'webcam'].map(mode => (
            <button
              key={mode}
              onClick={() => { setInputMode(mode); setFile(null) }}
              style={{
                padding: '4px 12px', borderRadius: '6px', fontSize: '0.8rem',
                border: '1px solid var(--border)',
                background: inputMode === mode ? 'var(--color-ye)' : 'transparent',
                color: inputMode === mode ? 'white' : 'var(--text-muted)',
                cursor: 'pointer',
              }}
            >
              {mode === 'upload' ? '📁 Upload' : '📷 Webcam'}
            </button>
          ))}
        </div>

        {inputMode === 'upload' ? (
          <ImageUploader file={file} onFile={setFile} />
        ) : (
          <WebcamCapture
            onCapture={(blob) => { setFile(blob); run(blob) }}
            captureLabel="Capture & Detect + Segment"
          />
        )}

        <input className="input" placeholder="person, hole, motorcycle" value={prompt} onChange={e => setPrompt(e.target.value)} />
        <div className="flex gap-2">
          <input type="number" min="0.05" max="0.95" step="0.05" className="input" style={{ width: '90px' }} value={confidence} onChange={e => setConfidence(parseFloat(e.target.value))} />
          {inputMode === 'upload' && (
            <button className="btn btn-primary" style={{ flex: 1 }} onClick={() => run()} disabled={!file || isPending}>
              {isPending ? <LoadingSpinner size={14} color="white" /> : null} {isPending ? 'Proses...' : 'Detect + Segment →'}
            </button>
          )}
        </div>
        {error && <div style={{ color: 'var(--color-critical)', fontSize: '0.8rem' }}>Error: {error.message}</div>}
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
        {data ? (
          <>
            <AnnotatedImage base64={data.image_annotated_base64} model="yoloe" inferenceMs={data.inference_time_ms} />
            <InferenceTimer ms={data.inference_time_ms} />
            <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', maxHeight: '340px', overflowY: 'auto' }}>
              {data.detections?.map((det, i) => <DetectionCard key={i} det={det} />)}
            </div>
          </>
        ) : <EmptyResult />}
      </div>
    </div>
  )
}

// ─── Tab 2: Prompt-Free ────────────────────────────────────────────────────────
function PromptFreeTab() {
  const [inputMode, setInputMode] = useState('upload')
  const [file, setFile] = useState(null)
  const [confidence, setConfidence] = useState(0.25)
  const { mutate, data, isPending, error } = useMutation({ mutationFn: yoloePromptFree })

  const run = (fileToRun) => {
    const f = fileToRun || file
    if (!f) return
    const fd = new FormData()
    fd.append('file', f)
    fd.append('confidence', confidence)
    mutate(fd)
  }

  return (
    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.5rem' }}>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
        <div style={{
          display: 'inline-flex', gap: '6px', alignItems: 'center', width: 'fit-content',
          padding: '5px 12px', borderRadius: '99px',
          background: 'rgba(16, 185, 129, 0.12)', border: '1px solid rgba(16, 185, 129, 0.3)',
          fontSize: '0.78rem', color: 'var(--color-ye)',
        }}>
          ⭐ EXCLUSIVE — Hanya YOLOE yang bisa ini!
        </div>
        <InfoBox color="var(--color-ye)">
          🤖 <strong>Tidak perlu prompt.</strong> YOLOE deteksi semua objek relevan sendiri. Mode "Scan Sekitar" Ocula.
        </InfoBox>

        {/* Input Mode Toggle */}
        <div style={{ display: 'flex', gap: '6px' }}>
          {['upload', 'webcam'].map(mode => (
            <button
              key={mode}
              onClick={() => { setInputMode(mode); setFile(null) }}
              style={{
                padding: '4px 12px', borderRadius: '6px', fontSize: '0.8rem',
                border: '1px solid var(--border)',
                background: inputMode === mode ? 'var(--color-ye)' : 'transparent',
                color: inputMode === mode ? 'white' : 'var(--text-muted)',
                cursor: 'pointer',
              }}
            >
              {mode === 'upload' ? '📁 Upload' : '📷 Webcam'}
            </button>
          ))}
        </div>

        {inputMode === 'upload' ? (
          <ImageUploader file={file} onFile={setFile} />
        ) : (
          <WebcamCapture
            onCapture={(blob) => { setFile(blob); run(blob) }}
            captureLabel="Capture & Scan Sekitar"
          />
        )}

        <div className="flex gap-2">
          <input type="number" min="0.05" max="0.95" step="0.05" className="input" style={{ width: '90px' }} value={confidence} onChange={e => setConfidence(parseFloat(e.target.value))} />
          {inputMode === 'upload' && (
            <button className="btn" style={{ flex: 1, background: 'var(--color-ye)', color: 'white' }} onClick={() => run()} disabled={!file || isPending}>
              {isPending ? <LoadingSpinner size={14} color="white" /> : '🔭'} {isPending ? 'Scanning...' : 'Scan Sekitar'}
            </button>
          )}
        </div>
        {error && <div style={{ color: 'var(--color-critical)', fontSize: '0.8rem' }}>Error: {error.message}</div>}
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
        {data ? (
          <>
            <AnnotatedImage base64={data.image_annotated_base64} model="yoloe" inferenceMs={null} />
            {/* PF Mode badge */}
            {data.pf_mode && (
              <div style={{
                padding: '6px 10px', borderRadius: '6px', fontSize: '0.75rem',
                background: data.pf_mode === 'proper'
                  ? 'rgba(16,185,129,0.1)' : 'rgba(234,179,8,0.1)',
                border: `1px solid ${data.pf_mode === 'proper' ? 'rgba(16,185,129,0.3)' : 'rgba(234,179,8,0.3)'}`,
                color: 'var(--text-muted)',
              }}>
                {data.pf_mode === 'proper' ? '✅' : '⚠️'} {data.pf_note}
              </div>
            )}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', maxHeight: '340px', overflowY: 'auto' }}>
              {data.detections?.map((det, i) => <DetectionCard key={i} det={det} />)}
            </div>
          </>
        ) : <EmptyResult />}
      </div>
    </div>
  )
}

// ─── Tab 3: Visual Prompt (SAVPE) ─────────────────────────────────────────────
function VisualPromptTab() {
  const [visualMode, setVisualMode] = useState('intra') // 'intra' | 'cross'
  const [frame, setFrame] = useState(null)
  const [refFile, setRefFile] = useState(null)
  const [bboxInput, setBboxInput] = useState('') // "x1,y1,x2,y2" per baris
  const { mutate, data, isPending, error } = useMutation({ mutationFn: yoloeVisualPrompt })

  const run = () => {
    if (!frame) return

    // Parse bbox dari input text "x1,y1,x2,y2" per baris
    const bboxLines = bboxInput.trim().split('\n').filter(l => l.trim())
    if (bboxLines.length === 0) {
      alert('Masukkan minimal 1 bbox (format: x1,y1,x2,y2)')
      return
    }

    let bboxes
    try {
      bboxes = bboxLines.map(line => {
        const parts = line.split(',').map(v => parseFloat(v.trim()))
        if (parts.length !== 4 || parts.some(isNaN)) {
          throw new Error(`Format bbox salah: "${line}". Harus: x1,y1,x2,y2`)
        }
        return parts
      })
    } catch (e) {
      alert(e.message)
      return
    }

    const fd = new FormData()
    fd.append('frame_file', frame)
    fd.append('bboxes', JSON.stringify(bboxes))
    if (visualMode === 'cross' && refFile) {
      fd.append('ref_file', refFile)
    }
    mutate(fd)
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      <InfoBox color="var(--color-ye)">
        🎯 <strong>Powered by SAVPE module.</strong> Tentukan bbox objek referensi di gambar →
        YOLOE cari objek serupa menggunakan visual embedding (bukan text).
      </InfoBox>

      {/* Mode Toggle */}
      <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
        <span style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>Mode:</span>
        {[
          { id: 'intra', label: 'Intra-Image', desc: 'Detect dalam gambar yang sama' },
          { id: 'cross', label: 'Cross-Image', desc: 'Detect di gambar target berbeda' },
        ].map(m => (
          <button
            key={m.id}
            onClick={() => setVisualMode(m.id)}
            title={m.desc}
            style={{
              padding: '4px 12px', borderRadius: '6px', fontSize: '0.8rem',
              border: '1px solid var(--border)',
              background: visualMode === m.id ? 'var(--color-ye)' : 'transparent',
              color: visualMode === m.id ? 'white' : 'var(--text-muted)',
              cursor: 'pointer',
            }}
          >
            {m.label}
          </button>
        ))}
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: visualMode === 'cross' ? '1fr 1fr' : '1fr', gap: '1rem' }}>
        <div>
          <label style={{ fontSize: '0.8rem', color: 'var(--text-muted)', display: 'block', marginBottom: '6px' }}>
            {visualMode === 'cross' ? 'Frame Sumber (berisi objek referensi)' : 'Frame (sekaligus target)'}
          </label>
          <ImageUploader file={frame} onFile={setFrame} />
        </div>
        {visualMode === 'cross' && (
          <div>
            <label style={{ fontSize: '0.8rem', color: 'var(--text-muted)', display: 'block', marginBottom: '6px' }}>
              Target Image (cari objek serupa di sini)
            </label>
            <ImageUploader file={refFile} onFile={setRefFile} label="Upload Target Image" />
          </div>
        )}
      </div>

      <div>
        <label style={{ fontSize: '0.8rem', color: 'var(--text-muted)', display: 'block', marginBottom: '6px' }}>
          Bounding Box Referensi (format: <code>x1,y1,x2,y2</code> — satu per baris)
        </label>
        <textarea
          className="input"
          rows={3}
          placeholder={"100,200,300,400\n50,60,150,200"}
          value={bboxInput}
          onChange={e => setBboxInput(e.target.value)}
          style={{ fontFamily: 'Space Mono', fontSize: '0.82rem', resize: 'vertical' }}
        />
        <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: '4px' }}>
          💡 Koordinat pixel dari bbox objek referensi di Frame Sumber.
          Buka gambar di image viewer untuk mendapatkan koordinat yang tepat.
        </div>
      </div>

      <button
        className="btn"
        style={{ width: 'fit-content', background: 'var(--color-ye)', color: 'white' }}
        onClick={run}
        disabled={!frame || isPending || (visualMode === 'cross' && !refFile)}
      >
        {isPending ? <LoadingSpinner size={14} color="white" /> : '🔍'} Detect via Visual Prompt
      </button>

      {data && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
          <AnnotatedImage base64={data.image_annotated_base64} model="yoloe" inferenceMs={data.inference_ms} />
          <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
            📌 {data.note} — {data.total_count} objek terdeteksi
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
            {data.detections?.map((det, i) => <DetectionCard key={i} det={det} />)}
          </div>
        </div>
      )}
      {error && <div style={{ color: 'var(--color-critical)', fontSize: '0.8rem' }}>Error: {error.message}</div>}
    </div>
  )
}

export default function Yoloe() {
  const [tab, setTab] = useState(0)

  return (
    <div className="animate-fade-in" style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      <div>
        <div className="flex items-center gap-3 mb-2">
          <ModelTag model="yoloe" />
          <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', fontFamily: 'Space Mono' }}>ICCV 2025</span>
        </div>
        <h1 style={{ fontSize: '1.4rem', marginBottom: '0.3rem' }}>YOLOE</h1>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.875rem' }}>
          Real-time detection + segmentasi. Satu-satunya model dengan prompt-free mode & visual prompt SAVPE.
        </p>
      </div>
      <div className="tab-list" style={{ width: 'fit-content' }}>
        {TABS.map((t, i) => (
          <button key={t} className={`tab-btn ${tab === i ? 'active' : ''}`} onClick={() => setTab(i)}>{t}</button>
        ))}
      </div>
      {tab === 0 && <TextMaskTab />}
      {tab === 1 && <PromptFreeTab />}
      {tab === 2 && <VisualPromptTab />}
    </div>
  )
}
