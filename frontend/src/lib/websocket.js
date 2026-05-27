// src/lib/websocket.js
const WS_BASE = import.meta.env.VITE_WS_URL || 'ws://localhost:8000'

export class StreamWebSocket {
  constructor({ model = 'yolo_world', prompt = null, confidence = 0.30, onMessage, onError, onOpen, onClose }) {
    this.ws = null
    this.model = model
    this.prompt = prompt
    this.confidence = confidence
    this.onMessage = onMessage
    this.onError = onError
    this.onOpen = onOpen
    this.onClose = onClose
  }

  connect() {
    this.ws = new WebSocket(`${WS_BASE}/ws/stream`)
    this.ws.binaryType = 'arraybuffer'

    this.ws.onopen = () => {
      this.ws.send(JSON.stringify({
        model: this.model,
        prompt: this.prompt,
        confidence: this.confidence,
      }))
      this.onOpen?.()
    }

    this.ws.onmessage = (e) => {
      try {
        this.onMessage(JSON.parse(e.data))
      } catch (err) {
        console.error('WS parse error:', err)
      }
    }

    this.ws.onerror = (e) => this.onError?.(e)
    this.ws.onclose = () => this.onClose?.()
  }

  sendFrame(jpegBlob) {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(jpegBlob)
    }
  }

  updateConfig(config) {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(config))
    }
  }

  disconnect() {
    this.ws?.close()
    this.ws = null
  }

  get isConnected() {
    return this.ws?.readyState === WebSocket.OPEN
  }
}

export class VideoPlaybackWebSocket {
  constructor({ model, fps = 5, prompt = null, confidence = 0.30, onFrame, onEnd, onError, onInfo }) {
    this.params = new URLSearchParams({
      model,
      fps: String(fps),
      confidence: String(confidence),
      ...(prompt && { prompt }),
    })
    this.onFrame = onFrame
    this.onEnd = onEnd
    this.onError = onError
    this.onInfo = onInfo
    this.ws = null
  }

  connect() {
    this.ws = new WebSocket(`${WS_BASE}/ws/video-playback?${this.params}`)

    this.ws.onmessage = (e) => {
      try {
        const data = JSON.parse(e.data)
        if (data.type === 'frame') this.onFrame?.(data)
        else if (data.type === 'video_end') this.onEnd?.(data)
        else if (data.type === 'video_info') this.onInfo?.(data)
        else if (data.type === 'error') this.onError?.(new Error(data.message))
      } catch (err) {
        console.error('VideoPlayback WS parse error:', err)
      }
    }

    this.ws.onerror = (e) => this.onError?.(e)
  }

  disconnect() {
    this.ws?.close()
    this.ws = null
  }
}
