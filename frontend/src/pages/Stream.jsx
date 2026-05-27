// src/pages/Stream.jsx
import { useState, useRef, useEffect, useCallback } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Play, Square, Camera, Video, Wifi, WifiOff } from 'lucide-react'
import { getStreamInfo } from '../lib/api.js'
import { StreamWebSocket, VideoPlaybackWebSocket } from '../lib/websocket.js'
import { MODEL_META } from '../lib/constants.js'
import DetectionCard from '../components/ui/DetectionCard.jsx'
import ModelTag from '../components/ui/ModelTag.jsx'
import InferenceTimer from '../components/ui/InferenceTimer.jsx'

const MODEL_OPTS = [
  { key: 'yolo_world', label: 'YOLO-World' },
  { key: 'yoloe', label: 'YOLOE' },
  { key: 'grounding_dino', label: 'Grounding DINO' },
  { key: 'grounded_sam', label: 'Grounded-SAM' },
]

export default function Stream() {
  const [source, setSource] = useState('webcam')
  const [model, setModel] = useState('yolo_world')
  const [confidence, setConfidence] = useState(0.30)
  const [fps, setFps] = useState(5)
  const [running, setRunning] = useState(false)
  const [detections, setDetections] = useState([])
  const [messages, setMessages] = useState([])
  const [inferenceMs, setInferenceMs] = useState(null)
  const [frameCount, setFrameCount] = useState(0)
  const [wsStatus, setWsStatus] = useState('idle')
  const [videoFrame, setVideoFrame] = useState(null)
  const [cameraWarning, setCameraWarning] = useState(null)

  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const wsRef = useRef(null)
  const streamRef = useRef(null)
  const intervalRef = useRef(null)

  const { data: streamInfo } = useQuery({
    queryKey: ['stream-info'],
    queryFn: getStreamInfo,
    retry: false,
  })

  const stop = useCallback(() => {
    clearInterval(intervalRef.current)
    wsRef.current?.disconnect()
    wsRef.current = null
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(t => t.stop())
      streamRef.current = null
    }
    setRunning(false)
    setWsStatus('idle')
    setVideoFrame(null)
  }, [])

  const startWebcam = useCallback(async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } })
      streamRef.current = stream
      if (videoRef.current) videoRef.current.srcObject = stream

      const ws = new StreamWebSocket({
        model, confidence,
        onOpen: () => setWsStatus('connected'),
        onClose: () => { setWsStatus('idle'); setRunning(false) },
        onError: () => setWsStatus('error'),
        onMessage: (msg) => {
          if (msg.type === 'detections') {
            setDetections(msg.detections || [])
            setMessages(prev => [...(msg.messages || []), ...prev].slice(0, 8))
            setInferenceMs(msg.inference_ms)
            setFrameCount(c => c + 1)
            setCameraWarning(null)
          } else if (msg.type === 'camera_warning') {
            setCameraWarning(msg.issues?.[0])
          }
        },
      })
      wsRef.current = ws
      ws.connect()

      // Capture frames
      const canvas = canvasRef.current
      const ctx = canvas?.getContext('2d')

      intervalRef.current = setInterval(() => {
        if (!videoRef.current || !canvas || !ctx) return
        canvas.width = 640
        canvas.height = 480
        ctx.drawImage(videoRef.current, 0, 0, 640, 480)
        canvas.toBlob(blob => {
          if (blob) ws.sendFrame(blob)
        }, 'image/jpeg', 0.8)
      }, 1000 / fps)

    } catch (err) {
      console.error('Webcam error:', err)
      setWsStatus('error')
      setRunning(false)
    }
  }, [model, confidence, fps])

  const startVideo = useCallback(() => {
    const ws = new VideoPlaybackWebSocket({
      model, fps, confidence,
      onInfo: (info) => console.log('Video info:', info),
      onFrame: (data) => {
        setVideoFrame(data.frame_base64)
        setDetections(data.detections || [])
        setInferenceMs(data.inference_ms)
        setFrameCount(c => c + 1)
      },
      onEnd: () => { setRunning(false); setWsStatus('idle') },
      onError: (e) => { setWsStatus('error'); setRunning(false) },
    })
    wsRef.current = ws
    ws.connect()
    setWsStatus('connected')
  }, [model, fps, confidence])

  const start = useCallback(async () => {
    setRunning(true)
    setDetections([])
    setMessages([])
    setFrameCount(0)
    setWsStatus('connecting')

    if (source === 'webcam') await startWebcam()
    else startVideo()
  }, [source, startWebcam, startVideo])

  useEffect(() => () => stop(), [stop])

  const modelMeta = MODEL_META[model] || MODEL_META.yolo_world

  return (
    <div className="animate-fade-in" style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      <div>
        <h1 style={{ fontSize: '1.4rem', marginBottom: '0.3rem' }}>Live Stream Detection</h1>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.875rem' }}>
          Real-time detection dari webcam atau video.mp4 menggunakan model pilihan.
        </p>
      </div>

      {/* Controls */}
      <div className="card" style={{ padding: '1.25rem', display: 'flex', flexDirection: 'column', gap: '1rem' }}>
        {/* Source toggle */}
        <div>
          <label style={{ fontSize: '0.8rem', color: 'var(--text-muted)', display: 'block', marginBottom: '6px' }}>Sumber</label>
          <div className="tab-list" style={{ width: 'fit-content' }}>
            <button
              className={`tab-btn ${source === 'webcam' ? 'active' : ''}`}
              onClick={() => !running && setSource('webcam')}
            >
              <Camera size={13} style={{ display: 'inline', marginRight: '5px' }} />Webcam
            </button>
            <button
              className={`tab-btn ${source === 'video' ? 'active' : ''}`}
              onClick={() => !running && setSource('video')}
            >
              <Video size={13} style={{ display: 'inline', marginRight: '5px' }} />
              Video File {streamInfo?.video_file?.exists ? '✅' : '❌'}
            </button>
          </div>
        </div>

        {/* Model & params */}
        <div style={{ display: 'flex', gap: '1rem', flexWrap: 'wrap', alignItems: 'flex-end' }}>
          <div>
            <label style={{ fontSize: '0.8rem', color: 'var(--text-muted)', display: 'block', marginBottom: '4px' }}>Model</label>
            <select className="input" style={{ width: 'auto' }} value={model} onChange={e => setModel(e.target.value)} disabled={running}>
              {MODEL_OPTS.map(o => <option key={o.key} value={o.key}>{o.label}</option>)}
            </select>
          </div>
          <div>
            <label style={{ fontSize: '0.8rem', color: 'var(--text-muted)', display: 'block', marginBottom: '4px' }}>Confidence</label>
            <input type="range" min="0.10" max="0.90" step="0.05" value={confidence}
              onChange={e => setConfidence(parseFloat(e.target.value))}
              style={{ accentColor: modelMeta.color, width: '120px' }}
              disabled={running}
            />
            <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginLeft: '8px' }}>{confidence.toFixed(2)}</span>
          </div>
          {source === 'video' && (
            <div>
              <label style={{ fontSize: '0.8rem', color: 'var(--text-muted)', display: 'block', marginBottom: '4px' }}>FPS</label>
              <input type="number" min="1" max="15" className="input" style={{ width: '70px' }}
                value={fps} onChange={e => setFps(parseInt(e.target.value))} disabled={running}
              />
            </div>
          )}

          <button
            className="btn"
            style={{
              background: running ? '#EF4444' : modelMeta.color,
              color: 'white', padding: '0.55rem 1.25rem',
            }}
            onClick={running ? stop : start}
          >
            {running ? <><Square size={14} /> Stop</> : <><Play size={14} /> Start Stream</>}
          </button>
        </div>

        {/* WS status */}
        <div className="flex items-center gap-2" style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
          {wsStatus === 'connected' && <><span style={{ color: '#10B981' }}>●</span> Connected</>}
          {wsStatus === 'connecting' && <><span style={{ color: 'var(--color-warning)' }}>●</span> Connecting...</>}
          {wsStatus === 'error' && <><span style={{ color: 'var(--color-critical)' }}>●</span> Error</>}
          {wsStatus === 'idle' && <><span style={{ color: 'var(--border)' }}>●</span> Idle</>}
          {running && <span style={{ marginLeft: '8px' }}>Frame: {frameCount}</span>}
          {inferenceMs != null && running && (
            <span style={{ marginLeft: '8px' }}><InferenceTimer ms={inferenceMs} showLabel={false} /></span>
          )}
        </div>
      </div>

      {/* Main display */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 320px', gap: '1rem' }}>
        {/* Video feed */}
        <div className="card" style={{ overflow: 'hidden', minHeight: '360px', position: 'relative' }}>
          {source === 'webcam' ? (
            <>
              <video ref={videoRef} autoPlay muted playsInline style={{ width: '100%', display: running ? 'block' : 'none', objectFit: 'contain' }} />
              <canvas ref={canvasRef} style={{ display: 'none' }} />
              {!running && (
                <div style={{
                  position: 'absolute', inset: 0, display: 'flex', alignItems: 'center',
                  justifyContent: 'center', flexDirection: 'column', gap: '8px',
                  color: 'var(--text-muted)',
                }}>
                  <Camera size={40} />
                  <span>Klik Start Stream untuk mulai</span>
                </div>
              )}
            </>
          ) : (
            <>
              {videoFrame ? (
                <img src={`data:image/jpeg;base64,${videoFrame}`} alt="frame" style={{ width: '100%', objectFit: 'contain' }} />
              ) : (
                <div style={{
                  position: 'absolute', inset: 0, display: 'flex', alignItems: 'center',
                  justifyContent: 'center', flexDirection: 'column', gap: '8px',
                  color: 'var(--text-muted)',
                }}>
                  <Video size={40} />
                  <span>video.mp4 {streamInfo?.video_file?.exists ? `(${streamInfo.video_file.duration_sec?.toFixed(0)}s)` : '— tidak ditemukan'}</span>
                </div>
              )}
            </>
          )}

          {/* Camera warning overlay */}
          {cameraWarning && (
            <div style={{
              position: 'absolute', top: '8px', left: '8px', right: '8px',
              padding: '8px 12px', borderRadius: '8px',
              background: 'rgba(245,158,11,0.9)', color: 'white',
              fontSize: '0.85rem', fontWeight: 600,
            }}>
              ⚠️ {cameraWarning}
            </div>
          )}
        </div>

        {/* Detection list + TTS */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
          <div className="card" style={{ padding: '1rem', flex: 1 }}>
            <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginBottom: '8px', fontFamily: 'Space Mono' }}>
              // DETECTIONS ({detections.length})
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', maxHeight: '220px', overflowY: 'auto' }}>
              {detections.length > 0
                ? detections.map((det, i) => <DetectionCard key={i} det={det} />)
                : <div style={{ color: 'var(--text-muted)', fontSize: '0.8rem', textAlign: 'center', padding: '1.5rem' }}>
                    {running ? 'Tidak ada deteksi...' : 'Belum ada data'}
                  </div>
              }
            </div>
          </div>

          {/* TTS messages */}
          <div className="card" style={{ padding: '1rem' }}>
            <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginBottom: '8px', fontFamily: 'Space Mono' }}>
              // TTS MESSAGES
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '5px', maxHeight: '150px', overflowY: 'auto' }}>
              {messages.length > 0
                ? messages.map((msg, i) => (
                  <div key={i} className="animate-slide-right" style={{
                    padding: '5px 8px', borderRadius: '6px',
                    background: msg.priority === 'critical' ? 'rgba(239,68,68,0.12)'
                      : msg.priority === 'warning' ? 'rgba(245,158,11,0.12)'
                      : 'rgba(16,185,129,0.08)',
                    borderLeft: `2px solid ${msg.priority === 'critical' ? 'var(--color-critical)'
                      : msg.priority === 'warning' ? 'var(--color-warning)' : 'var(--color-info)'}`,
                    fontSize: '0.8rem', color: 'var(--text-primary)',
                  }}>
                    🔊 {msg.text}
                  </div>
                ))
                : <div style={{ color: 'var(--text-muted)', fontSize: '0.78rem', textAlign: 'center', padding: '1rem' }}>
                    Pesan TTS akan muncul di sini
                  </div>
              }
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
