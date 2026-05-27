// src/lib/constants.js

export const MODEL_KEYS = ['yolo_world', 'yoloe', 'grounding_dino', 'grounded_sam']

export const MODEL_META = {
  yolo_world: {
    key: 'yolo_world',
    name: 'YOLO-World',
    shortName: 'YW',
    paper: 'CVPR 2024',
    color: '#3B82F6',
    colorVar: 'var(--color-yw)',
    route: '/yolo-world',
    tagline: 'Real-time open-vocabulary detector',
    repo: 'https://github.com/AILab-CVC/YOLO-World',
  },
  yoloe: {
    key: 'yoloe',
    name: 'YOLOE',
    shortName: 'YE',
    paper: 'ICCV 2025',
    color: '#10B981',
    colorVar: 'var(--color-ye)',
    route: '/yoloe',
    tagline: 'Real-time + segmentasi + prompt-free',
    repo: 'https://github.com/THU-MIG/yoloe',
  },
  grounding_dino: {
    key: 'grounding_dino',
    name: 'Grounding DINO',
    shortName: 'GD',
    paper: 'ECCV 2024',
    color: '#F59E0B',
    colorVar: 'var(--color-gd)',
    route: '/grounding-dino',
    tagline: 'Akurasi tertinggi, paham kalimat kompleks',
    repo: 'https://github.com/IDEA-Research/GroundingDINO',
  },
  grounded_sam: {
    key: 'grounded_sam',
    name: 'Grounded-SAM',
    shortName: 'GS',
    paper: 'arXiv 2024',
    color: '#EF4444',
    colorVar: 'var(--color-gs)',
    route: '/grounded-sam',
    tagline: 'Segmentasi pixel-perfect + hazard map',
    repo: 'https://github.com/IDEA-Research/Grounded-Segment-Anything',
  },
}

export const FEATURE_ROWS = [
  { key: 'open_vocabulary', label: 'Open Vocabulary' },
  { key: 'text_prompt', label: 'Text Prompt' },
  { key: 'image_prompt', label: 'Image Prompt' },
  { key: 'prompt_free', label: 'Prompt-Free' },
  { key: 'segmentation', label: 'Segmentasi' },
  { key: 'complex_sentences', label: 'Kalimat Kompleks' },
  { key: 'realtime', label: 'Real-time (<50ms)' },
  { key: 'on_device_android', label: 'On-device Android' },
]

export const DANGER_META = {
  critical: { label: 'BAHAYA', color: '#EF4444', dot: '●' },
  warning: { label: 'HATI-HATI', color: '#F59E0B', dot: '◐' },
  info: { label: 'INFO', color: '#10B981', dot: '○' },
}

// Static fallback feature matrix (jika /api/compare/features gagal)
export const STATIC_FEATURES = {
  yolo_world: {
    open_vocabulary: true, text_prompt: true, image_prompt: true,
    prompt_free: false, segmentation: false, complex_sentences: false,
    realtime: true, on_device_android: true,
  },
  yoloe: {
    open_vocabulary: true, text_prompt: true, image_prompt: true,
    prompt_free: true, segmentation: true, complex_sentences: false,
    realtime: true, on_device_android: true,
  },
  grounding_dino: {
    open_vocabulary: true, text_prompt: true, image_prompt: false,
    prompt_free: false, segmentation: false, complex_sentences: true,
    realtime: false, on_device_android: false,
  },
  grounded_sam: {
    open_vocabulary: true, text_prompt: true, image_prompt: false,
    prompt_free: false, segmentation: true, complex_sentences: true,
    realtime: false, on_device_android: false,
  },
}
