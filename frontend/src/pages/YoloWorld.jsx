// src/pages/YoloWorld.jsx
import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { yoloWorldDetect, yoloWorldImagePrompt, yoloWorldDescribe } from '../lib/api.js'
import ImageUploader from '../components/ui/ImageUploader.jsx'
import AnnotatedImage from '../components/ui/AnnotatedImage.jsx'
import DetectionCard from '../components/ui/DetectionCard.jsx'
import InferenceTimer from '../components/ui/InferenceTimer.jsx'
import ModelTag from '../components/ui/ModelTag.jsx'
import { LoadingSpinner } from '../components/ui/LoadingSpinner.jsx'

const TABS = ['Text Detect', 'Image Prompt', 'Describe Scene']

export default function YoloWorld() {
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
        {TABS.map((t, i) => (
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
        {!data && <EmptyResult />}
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
        ) : <EmptyResult />}
      </div>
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
