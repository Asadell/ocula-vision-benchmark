// ==========================================
// FILE: frontend/src/pages/Yoloe.jsx
// ==========================================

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

const TABS_YOLOE = ['Text + Mask', 'Prompt-Free ⭐', 'Visual Prompt']

function InfoBoxYoloe({ children, color }) {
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

function EmptyResultYoloe() {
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

function TextMaskTab() {
  const [file, setFile] = useState(null)
  const [prompt, setPrompt] = useState('')
  const [confidence, setConfidence] = useState(0.30)
  const { mutate, data, isPending, error } = useMutation({ mutationFn: yoloeDetect })

  const run = () => {
    if (!file) return
    const fd = new FormData()
    fd.append('file', file)
    fd.append('confidence', confidence)
    if (prompt.trim()) fd.append('prompt', prompt.trim())
    mutate(fd)
  }

  return (
    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.5rem' }}>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
        <InfoBoxYoloe color="var(--color-ye)">
          💡 YOLOE memberikan info <strong>mask area %</strong> — tahu seberapa besar lubang/rintangan
        </InfoBoxYoloe>
        <ImageUploader file={file} onFile={setFile} />
        <input className="input" placeholder="person, hole, motorcycle" value={prompt} onChange={e => setPrompt(e.target.value)} />
        <div className="flex gap-2">
          <input type="number" min="0.05" max="0.95" step="0.05" className="input" style={{ width: '90px' }} value={confidence} onChange={e => setConfidence(parseFloat(e.target.value))} />
          <button className="btn btn-primary" style={{ flex: 1 }} onClick={run} disabled={!file || isPending}>
            {isPending ? <LoadingSpinner size={14} color="white" /> : null} {isPending ? 'Proses...' : 'Detect + Segment →'}
          </button>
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
        ) : <EmptyResultYoloe />}
      </div>
    </div>
  )
}

function PromptFreeTab() {
  const [file, setFile] = useState(null)
  const [confidence, setConfidence] = useState(0.35)
  const { mutate, data, isPending, error } = useMutation({ mutationFn: yoloePromptFree })

  const run = () => {
    if (!file) return
    const fd = new FormData()
    fd.append('file', file)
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
        <InfoBoxYoloe color="var(--color-ye)">
          🤖 <strong>Tidak perlu prompt.</strong> YOLOE deteksi semua objek relevan sendiri. Mode "Scan Sekitar" Ocula.
        </InfoBoxYoloe>
        <ImageUploader file={file} onFile={setFile} />
        <div className="flex gap-2">
          <input type="number" min="0.05" max="0.95" step="0.05" className="input" style={{ width: '90px' }} value={confidence} onChange={e => setConfidence(parseFloat(e.target.value))} />
          <button className="btn" style={{ flex: 1, background: 'var(--color-ye)', color: 'white' }} onClick={run} disabled={!file || isPending}>
            {isPending ? <LoadingSpinner size={14} color="white" /> : '🔭'} {isPending ? 'Scanning...' : 'Scan Sekitar'}
          </button>
        </div>
        {error && <div style={{ color: 'var(--color-critical)', fontSize: '0.8rem' }}>Error: {error.message}</div>}
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
        {data ? (
          <>
            <AnnotatedImage base64={data.image_annotated_base64} model="yoloe" inferenceMs={null} />
            <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', maxHeight: '340px', overflowY: 'auto' }}>
              {data.detections?.map((det, i) => <DetectionCard key={i} det={det} />)}
            </div>
          </>
        ) : <EmptyResultYoloe />}
      </div>
    </div>
  )
}

function VisualPromptTab() {
  const [frame, setFileFrame] = useState(null)
  const [ref, setFileRef] = useState(null)
  const { mutate, data, isPending, error } = useMutation({ mutationFn: yoloeVisualPrompt })

  const run = () => {
    if (!frame || !ref) return
    const fd = new FormData()
    fd.append('frame_file', frame)
    fd.append('ref_file', ref)
    mutate(fd)
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      <InfoBoxYoloe color="var(--color-ye)">
        🎯 <strong>Powered by SAVPE module.</strong> Upload gambar referensi → YOLOE cari objek serupa di frame target.
      </InfoBoxYoloe>
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1rem' }}>
        <div>
          <label style={{ fontSize: '0.8rem', color: 'var(--text-muted)', display: 'block', marginBottom: '6px' }}>Frame Target</label>
          <ImageUploader file={frame} onFile={setFileFrame} label="Upload Frame" />
        </div>
        <div>
          <label style={{ fontSize: '0.8rem', color: 'var(--text-muted)', display: 'block', marginBottom: '6px' }}>Gambar Referensi</label>
          <ImageUploader file={ref} onFile={setFileRef} label="Upload Referensi" />
        </div>
      </div>
      <button className="btn" style={{ width: 'fit-content', background: 'var(--color-ye)', color: 'white' }} onClick={run} disabled={!frame || !ref || isPending}>
        {isPending ? <LoadingSpinner size={14} color="white" /> : '🔍'} Detect via Visual Prompt
      </button>
      {data && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
          {data.detections?.map((det, i) => <DetectionCard key={i} det={det} />)}
        </div>
      )}
      {error && <div style={{ color: 'var(--color-critical)', fontSize: '0.8rem' }}>Error: {error.message}</div>}
    </div>
  )
}

export function Yoloe() {
  const [tab, setTab] = useState(0)

  return (
    <div className="animate-fade-in" style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      <div>
        <div className="flex items-center gap-3 mb-2">
          <ModelTag model="yoloe" />
          <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', fontFamily: 'Space Mono' }}>ICCV 2025</span>
        </div>
        <h1 style={{ fontSize: '1.4rem', marginBottom: '0.3rem' }}>YOLOE</h1>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.875rem' }}>Real-time detection + segmentasi. Satu-satunya model dengan prompt-free mode.</p>
      </div>
      <div className="tab-list" style={{ width: 'fit-content' }}>
        {TABS_YOLOE.map((t, i) => (
          <button key={t} className={`tab-btn ${tab === i ? 'active' : ''}`} onClick={() => setTab(i)}>{t}</button>
        ))}
      </div>
      {tab === 0 && <TextMaskTab />}
      {tab === 1 && <PromptFreeTab />}
      {tab === 2 && <VisualPromptTab />}
    </div>
  )
}


// ==========================================
// FILE: frontend/src/pages/YoloWorld.jsx
// ==========================================

// src/pages/YoloWorld.jsx
import { yoloWorldDetect, yoloWorldImagePrompt, yoloWorldDescribe } from '../lib/api.js'

const TABS_YW = ['Text Detect', 'Image Prompt', 'Describe Scene']

export function YoloWorld() {
  const [tab, setTab] = useState(0)

  return (
    <div className="animate-fade-in" style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      {/* Header */}
      <div className="flex items-start justify-between gap-4 flex-wrap">
        <div>
          <div className="flex items-center gap-3 mb-2">
            <ModelTag model="yolo_world" />
            <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', fontFamily: 'Space Mono' }}>CVPR 2024</span>
          </div>
          <h1 style={{ fontSize: '1.4rem', marginBottom: '0.3rem' }}>YOLO-World</h1>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.875rem' }}>
            Real-time open-vocabulary object detection. Re-param zero overhead saat deploy.
          </p>
        </div>
      </div>

      {/* Tabs */}
      <div className="tab-list" style={{ width: 'fit-content' }}>
        {TABS_YW.map((t, i) => (
          <button key={t} className={`tab-btn ${tab === i ? 'active' : ''}`} onClick={() => setTab(i)}>
            {t}
          </button>
        ))}
      </div>

      {tab === 0 && <TextDetectTab />}
      {tab === 1 && <ImagePromptTab />}
      {tab === 2 && <DescribeSceneTab />}
    </div>
  )
}

function TextDetectTab() {
  const [file, setFile] = useState(null)
  const [prompt, setPrompt] = useState('')
  const [confidence, setConfidence] = useState(0.30)
  const { mutate, data, isPending, error } = useMutation({ mutationFn: yoloWorldDetect })

  const run = () => {
    if (!file) return
    const fd = new FormData()
    fd.append('file', file)
    fd.append('confidence', confidence)
    if (prompt.trim()) fd.append('prompt', prompt.trim())
    mutate(fd)
  }

  return (
    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.5rem' }}>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
        <ImageUploader file={file} onFile={setFile} />
        <div>
          <label style={{ fontSize: '0.8rem', color: 'var(--text-muted)', display: 'block', marginBottom: '4px' }}>
            Prompt (pisah koma, kosong = default Ocula)
          </label>
          <input className="input" placeholder="person, motorcycle, hole, stairs" value={prompt} onChange={e => setPrompt(e.target.value)} />
        </div>
        <div className="flex items-center gap-3">
          <div>
            <label style={{ fontSize: '0.8rem', color: 'var(--text-muted)', display: 'block', marginBottom: '4px' }}>Confidence</label>
            <input type="number" min="0.05" max="0.95" step="0.05" className="input" style={{ width: '90px' }} value={confidence} onChange={e => setConfidence(parseFloat(e.target.value))} />
          </div>
          <button className="btn btn-primary" style={{ alignSelf: 'flex-end', flex: 1 }} onClick={run} disabled={!file || isPending}>
            {isPending ? <LoadingSpinner size={14} color="white" /> : null} {isPending ? 'Mendeteksi...' : 'Detect →'}
          </button>
        </div>
        {error && <div style={{ color: 'var(--color-critical)', fontSize: '0.8rem' }}>Error: {error.message}</div>}
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
        {data && (
          <>
            <AnnotatedImage base64={data.image_annotated_base64} model="yolo_world" inferenceMs={data.inference_time_ms} />
            <div className="flex items-center gap-4">
              <InferenceTimer ms={data.inference_time_ms} />
              <span style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>{data.total_count} objek</span>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', maxHeight: '340px', overflowY: 'auto' }}>
              {data.detections?.map((det, i) => <DetectionCard key={i} det={det} />)}
            </div>
          </>
        )}
        {!data && <EmptyResultYW />}
      </div>
    </div>
  )
}

function ImagePromptTab() {
  const [frame, setFrame] = useState(null)
  const [ref, setRef] = useState(null)
  const { mutate, data, isPending, error } = useMutation({ mutationFn: yoloWorldImagePrompt })

  const run = () => {
    if (!frame || !ref) return
    const fd = new FormData()
    fd.append('frame_file', frame)
    fd.append('ref_file', ref)
    mutate(fd)
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      <div style={{
        display: 'inline-flex', gap: '6px', alignItems: 'center',
        padding: '5px 12px', borderRadius: '99px',
        background: 'rgba(59, 130, 246, 0.12)', border: '1px solid rgba(59, 130, 246, 0.3)',
        fontSize: '0.78rem', color: 'var(--color-yw)',
      }}>
        ✨ YOLO-World v2.1 Exclusive — Image Prompt
      </div>
      <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>
        Upload gambar referensi → model cari objek serupa di frame target. Tidak perlu tahu nama objeknya.
      </p>
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1rem' }}>
        <div>
          <label style={{ fontSize: '0.8rem', color: 'var(--text-muted)', display: 'block', marginBottom: '6px' }}>Frame Target</label>
          <ImageUploader file={frame} onFile={setFrame} label="Upload Frame Target" />
        </div>
        <div>
          <label style={{ fontSize: '0.8rem', color: 'var(--text-muted)', display: 'block', marginBottom: '6px' }}>Gambar Referensi</label>
          <ImageUploader file={ref} onFile={setRef} label="Upload Gambar Referensi" />
        </div>
      </div>
      <button className="btn btn-primary" style={{ width: 'fit-content' }} onClick={run} disabled={!frame || !ref || isPending}>
        {isPending ? <LoadingSpinner size={14} color="white" /> : '🔍'} Detect Objek Serupa
      </button>
      {data && (
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1rem' }}>
          <AnnotatedImage base64={data.image_annotated_base64} model="yolo_world" inferenceMs={data.inference_ms} />
          <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
            <InferenceTimer ms={data.inference_ms} />
            {data.detections?.map((det, i) => <DetectionCard key={i} det={det} />)}
          </div>
        </div>
      )}
      {error && <div style={{ color: 'var(--color-critical)', fontSize: '0.8rem' }}>Error: {error.message}</div>}
    </div>
  )
}

function DescribeSceneTab() {
  const [file, setFile] = useState(null)
  const { mutate, data, isPending, error } = useMutation({ mutationFn: yoloWorldDescribe })

  const run = () => {
    if (!file) return
    const fd = new FormData()
    fd.append('file', file)
    mutate(fd)
  }

  return (
    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.5rem' }}>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>
          Upload gambar → YOLO-World deteksi → Claude generate narasi bahasa Indonesia untuk tunanetra.
        </p>
        <ImageUploader file={file} onFile={setFile} />
        <button className="btn btn-primary" onClick={run} disabled={!file || isPending}>
          {isPending ? <LoadingSpinner size={14} color="white" /> : '🔊'} Generate Narasi
        </button>
        {error && <div style={{ color: 'var(--color-critical)', fontSize: '0.8rem' }}>Error: {error.message}</div>}
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
        {data ? (
          <>
            <AnnotatedImage base64={null} model="yolo_world" />
            {data.scene_narration && (
              <div style={{
                padding: '1rem', borderRadius: '10px',
                background: 'rgba(59, 130, 246, 0.08)',
                border: '1px solid rgba(59, 130, 246, 0.2)',
              }}>
                <div style={{ fontSize: '0.75rem', color: 'var(--color-yw)', marginBottom: '8px', fontWeight: 600 }}>🔊 Narasi Audio</div>
                <div style={{ fontSize: '1rem', color: 'var(--text-primary)', lineHeight: 1.6 }}>{data.scene_narration}</div>
              </div>
            )}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
              {data.detections?.slice(0, 5).map((det, i) => <DetectionCard key={i} det={det} />)}
            </div>
          </>
        ) : <EmptyResultYW />}
      </div>
    </div>
  )
}

function EmptyResultYW() {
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


// ==========================================
// FILE: frontend/package.json
// ==========================================

/*
{
  "name": "frontend",
  "private": true,
  "version": "0.0.0",
  "type": "module",
  "dependencies": {
    "@tailwindcss/vite": "^4.3.0",
    "@tanstack/react-query": "^5.100.14",
    "axios": "^1.16.1",
    "clsx": "^2.1.1",
    "lucide-react": "^1.16.0",
    "react": "^19.2.6",
    "react-dom": "^19.2.6",
    "react-router-dom": "^7.15.1",
    "tailwindcss": "^4.3.0"
  },
  "devDependencies": {
    "vite": "^8.0.12"
  }
}
*/


// ==========================================
// FILE: frontend/.env.example
// ==========================================

// VITE_API_URL=http://localhost:8000
// VITE_WS_URL=ws://localhost:8000


// ==========================================
// FILE: frontend/.env
// ==========================================

// VITE_API_URL=http://localhost:8000
// VITE_WS_URL=ws://localhost:8000
