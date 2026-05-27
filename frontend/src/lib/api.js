// src/lib/api.js
const BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000'

async function handleResponse(res) {
  if (!res.ok) {
    const text = await res.text()
    throw new Error(`HTTP ${res.status}: ${text}`)
  }
  return res.json()
}

// ── Health ────────────────────────────────────────────
export const getHealth = () =>
  fetch(`${BASE}/health`).then(handleResponse)

export const getModelsStatus = () =>
  fetch(`${BASE}/api/models/status`).then(handleResponse)

// ── YOLO-World ────────────────────────────────────────
export const getYoloWorldInfo = () =>
  fetch(`${BASE}/api/yolo-world/info`).then(handleResponse)

export const yoloWorldDetect = (formData) =>
  fetch(`${BASE}/api/yolo-world/detect`, { method: 'POST', body: formData }).then(handleResponse)

export const yoloWorldDescribe = (formData) =>
  fetch(`${BASE}/api/yolo-world/describe-scene`, { method: 'POST', body: formData }).then(handleResponse)

export const yoloWorldImagePrompt = (formData) =>
  fetch(`${BASE}/api/yolo-world/detect-image-prompt`, { method: 'POST', body: formData }).then(handleResponse)

// ── YOLOE ─────────────────────────────────────────────
export const getYoloeInfo = () =>
  fetch(`${BASE}/api/yoloe/info`).then(handleResponse)

export const yoloeDetect = (formData) =>
  fetch(`${BASE}/api/yoloe/detect`, { method: 'POST', body: formData }).then(handleResponse)

export const yoloePromptFree = (formData) =>
  fetch(`${BASE}/api/yoloe/detect-prompt-free`, { method: 'POST', body: formData }).then(handleResponse)

export const yoloeVisualPrompt = (formData) =>
  fetch(`${BASE}/api/yoloe/detect-visual-prompt`, { method: 'POST', body: formData }).then(handleResponse)

// ── Grounding DINO ────────────────────────────────────
export const getGroundingDinoInfo = () =>
  fetch(`${BASE}/api/grounding-dino/info`).then(handleResponse)

export const gdDetect = (formData) =>
  fetch(`${BASE}/api/grounding-dino/detect`, { method: 'POST', body: formData }).then(handleResponse)

export const gdDescribe = (formData) =>
  fetch(`${BASE}/api/grounding-dino/describe-scene`, { method: 'POST', body: formData }).then(handleResponse)

export const gdComplexQuery = (formData) =>
  fetch(`${BASE}/api/grounding-dino/complex-query`, { method: 'POST', body: formData }).then(handleResponse)

// ── Grounded-SAM ──────────────────────────────────────
export const getGroundedSamInfo = () =>
  fetch(`${BASE}/api/grounded-sam/info`).then(handleResponse)

export const gsamAnalyze = (formData) =>
  fetch(`${BASE}/api/grounded-sam/analyze`, { method: 'POST', body: formData }).then(handleResponse)

export const gsamSafePath = (formData) =>
  fetch(`${BASE}/api/grounded-sam/safe-path`, { method: 'POST', body: formData }).then(handleResponse)

// ── Compare ───────────────────────────────────────────
export const compareAll = (formData) =>
  fetch(`${BASE}/api/compare/all`, { method: 'POST', body: formData }).then(handleResponse)

export const compareFeatures = () =>
  fetch(`${BASE}/api/compare/features`).then(handleResponse)

// ── Stream info ───────────────────────────────────────
export const getStreamInfo = () =>
  fetch(`${BASE}/api/stream/info`).then(handleResponse)
