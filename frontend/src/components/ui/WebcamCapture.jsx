// src/components/ui/WebcamCapture.jsx
/**
 * Komponen webcam capture untuk Guidio Vision Benchmark.
 *
 * API:
 *   <WebcamCapture
 *     onCapture={(blob: Blob) => void}   ← dipanggil setelah capture
 *     onCaptureAutoRun?={boolean}         ← langsung trigger setelah capture (default: true)
 *     captureLabel?={string}              ← label tombol capture
 *     width?={number}                     ← lebar preview (default: 640)
 *     height?={number}                    ← tinggi preview (default: 480)
 *   />
 *
 * Cara kerja:
 *   1. getUserMedia({ video: true }) → stream ke <video>
 *   2. Tombol "Capture" → gambar frame ke <canvas> → toBlob() → kirim ke parent
 *   3. Show preview hasil capture sebelum dikirim
 */
import { useRef, useState, useCallback, useEffect } from 'react'

export default function WebcamCapture({
  onCapture,
  onCaptureAutoRun = true,
  captureLabel = 'Capture & Detect',
  width = 640,
  height = 480,
}) {
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const streamRef = useRef(null)

  const [status, setStatus] = useState('idle') // idle | streaming | captured | error
  const [errorMsg, setErrorMsg] = useState(null)
  const [capturedUrl, setCapturedUrl] = useState(null)

  // Start kamera
  const startCamera = useCallback(async () => {
    setErrorMsg(null)
    setCapturedUrl(null)
    setStatus('idle')

    if (!navigator.mediaDevices?.getUserMedia) {
      setErrorMsg('Browser tidak mendukung akses kamera (getUserMedia tidak tersedia)')
      setStatus('error')
      return
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: width }, height: { ideal: height }, facingMode: 'environment' },
        audio: false,
      })
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
        videoRef.current.play()
      }
      setStatus('streaming')
    } catch (err) {
      const msg =
        err.name === 'NotAllowedError'
          ? 'Izin kamera ditolak. Klik ikon gembok di address bar untuk mengizinkan.'
          : err.name === 'NotFoundError'
          ? 'Tidak ada kamera yang terdeteksi di device ini.'
          : `Gagal akses kamera: ${err.message}`
      setErrorMsg(msg)
      setStatus('error')
    }
  }, [width, height])

  // Stop kamera
  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(t => t.stop())
      streamRef.current = null
    }
    if (videoRef.current) videoRef.current.srcObject = null
    setStatus('idle')
    setCapturedUrl(null)
  }, [])

  // Cleanup saat unmount
  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach(t => t.stop())
      }
    }
  }, [])

  // Capture frame
  const captureFrame = useCallback(() => {
    if (!videoRef.current || !canvasRef.current) return

    const video = videoRef.current
    const canvas = canvasRef.current
    canvas.width = video.videoWidth || width
    canvas.height = video.videoHeight || height

    const ctx = canvas.getContext('2d')
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height)

    canvas.toBlob(
      (blob) => {
        if (!blob) return
        // Preview
        const url = URL.createObjectURL(blob)
        setCapturedUrl(url)
        setStatus('captured')

        // Kirim ke parent
        if (onCapture) onCapture(blob)
      },
      'image/jpeg',
      0.92,
    )
  }, [width, height, onCapture])

  // Retake — kembali ke streaming
  const retake = useCallback(() => {
    if (capturedUrl) URL.revokeObjectURL(capturedUrl)
    setCapturedUrl(null)
    setStatus('streaming')
  }, [capturedUrl])

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
      {/* Canvas (tersembunyi, hanya untuk capture) */}
      <canvas ref={canvasRef} style={{ display: 'none' }} />

      {/* State: idle */}
      {status === 'idle' && (
        <div
          style={{
            display: 'flex', flexDirection: 'column', alignItems: 'center',
            justifyContent: 'center', gap: '12px',
            height: '200px', borderRadius: '10px',
            border: '1px dashed var(--border)',
            color: 'var(--text-muted)', fontSize: '0.875rem',
          }}
        >
          <span style={{ fontSize: '2.5rem' }}>📷</span>
          <button
            className="btn btn-primary"
            onClick={startCamera}
            style={{ width: 'fit-content' }}
          >
            Aktifkan Kamera
          </button>
        </div>
      )}

      {/* State: error */}
      {status === 'error' && (
        <div style={{
          padding: '12px', borderRadius: '10px',
          background: 'rgba(239, 68, 68, 0.08)', border: '1px solid rgba(239, 68, 68, 0.25)',
          fontSize: '0.82rem', color: 'var(--color-critical)',
          display: 'flex', flexDirection: 'column', gap: '8px',
        }}>
          <span>⚠️ {errorMsg}</span>
          <button className="btn" onClick={startCamera} style={{ width: 'fit-content', fontSize: '0.78rem' }}>
            Coba Lagi
          </button>
        </div>
      )}

      {/* State: streaming */}
      {(status === 'streaming' || status === 'captured') && (
        <div style={{ position: 'relative', borderRadius: '10px', overflow: 'hidden', border: '1px solid var(--border)' }}>
          {/* Live feed — sembunyikan saat sudah capture */}
          <video
            ref={videoRef}
            muted
            playsInline
            autoPlay
            style={{
              width: '100%', maxHeight: '240px', objectFit: 'cover',
              display: status === 'streaming' ? 'block' : 'none',
            }}
          />
          {/* Preview capture */}
          {capturedUrl && (
            <img
              src={capturedUrl}
              alt="Captured frame"
              style={{ width: '100%', maxHeight: '240px', objectFit: 'cover' }}
            />
          )}
          {/* Live badge */}
          {status === 'streaming' && (
            <div style={{
              position: 'absolute', top: '8px', left: '8px',
              display: 'flex', alignItems: 'center', gap: '5px',
              padding: '3px 8px', borderRadius: '99px',
              background: 'rgba(0,0,0,0.6)', fontSize: '0.7rem', color: 'white',
            }}>
              <span style={{
                width: '7px', height: '7px', borderRadius: '50%',
                background: '#ef4444', display: 'inline-block',
                animation: 'pulse 1.5s ease-in-out infinite',
              }} />
              LIVE
            </div>
          )}
        </div>
      )}

      {/* Controls */}
      {status === 'streaming' && (
        <div className="flex gap-2">
          <button className="btn btn-primary" style={{ flex: 1 }} onClick={captureFrame}>
            📸 {captureLabel}
          </button>
          <button
            className="btn"
            onClick={stopCamera}
            style={{ padding: '0 12px', color: 'var(--text-muted)' }}
            title="Matikan kamera"
          >
            ✕
          </button>
        </div>
      )}

      {status === 'captured' && (
        <div className="flex gap-2">
          <button className="btn" style={{ flex: 1 }} onClick={retake}>
            🔄 Ambil Ulang
          </button>
          <button
            className="btn"
            onClick={stopCamera}
            style={{ padding: '0 12px', color: 'var(--text-muted)' }}
            title="Matikan kamera"
          >
            ✕
          </button>
        </div>
      )}
    </div>
  )
}
