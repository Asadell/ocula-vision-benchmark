// src/components/ui/FeatureMatrix.jsx
import { useState } from 'react'

const FEATURES = [
  {
    key: 'open_vocabulary',
    label: 'Open Vocabulary',
    tooltip: 'Bisa deteksi objek apapun dari teks tanpa training ulang. Misal: langsung ketik "lubang trotoar" → langsung bisa deteksi, tanpa perlu dataset baru.',
    values: { yolo_world: true, yoloe: true, grounding_dino: true, grounded_sam: true },
  },
  {
    key: 'text_prompt',
    label: 'Text Prompt',
    tooltip: 'Input berupa teks kategori. YOLO-World & YOLOE: kata tunggal ("motor", "tangga"). Grounding DINO & SAM: bisa kalimat panjang ("lubang di tengah jalan").',
    values: { yolo_world: true, yoloe: true, grounding_dino: true, grounded_sam: true },
  },
  {
    key: 'image_prompt',
    label: 'Image Prompt',
    tooltip: 'Upload foto contoh objek → model cari yang mirip di frame kamera. Berguna kalau susah dideskripsikan dengan kata: foto contoh lubang → cari lubang serupa.',
    values: { yolo_world: true, yoloe: true, grounding_dino: false, grounded_sam: false },
  },
  {
    key: 'prompt_free',
    label: 'Prompt-Free Mode',
    tooltip: 'Deteksi semua objek relevan TANPA perlu sebut nama. Untuk mode "Scan Sekitar" di Ocula — pengguna tidak tahu harus minta cari apa, model putuskan sendiri.',
    values: { yolo_world: false, yoloe: true, grounding_dino: false, grounded_sam: false },
  },
  {
    key: 'segmentation',
    label: 'Segmentasi Mask',
    tooltip: 'Tahu batas persis piksel objek, bukan hanya kotak. Penting untuk estimasi UKURAN lubang jalan: lubang 5cm vs 50cm beda bahayanya, mask bisa membedakan.',
    values: { yolo_world: false, yoloe: true, grounding_dino: false, grounded_sam: true },
  },
  {
    key: 'complex_sentences',
    label: 'Kalimat Kompleks',
    tooltip: 'Memahami deskripsi panjang seperti "orang yang membawa barang besar" atau "kendaraan yang mendekat dari kanan". YOLO hanya paham kata tunggal, bukan kalimat.',
    values: { yolo_world: false, yoloe: false, grounding_dino: true, grounded_sam: true },
  },
  {
    key: 'realtime',
    label: 'Real-time (<50ms)',
    tooltip: 'Bisa proses 20+ frame per detik di GPU. Wajib untuk peringatan obstacle saat berjalan — kalau >200ms, pengguna bisa sudah menabrak sebelum diperingatkan.',
    values: { yolo_world: true, yoloe: true, grounding_dino: false, grounded_sam: false },
  },
  {
    key: 'on_device',
    label: 'On-device Android',
    tooltip: 'Bisa jalan langsung di HP via TFLite tanpa koneksi server. Untuk peringatan darurat <100ms di Ocula Layer 1 — tidak mengandalkan internet.',
    values: { yolo_world: true, yoloe: true, grounding_dino: false, grounded_sam: false },
  },
]

const MODEL_COLS = [
  { key: 'yolo_world',     abbr: 'YW', paper: 'CVPR 2024',  color: 'var(--color-yw)' },
  { key: 'yoloe',          abbr: 'YE', paper: 'ICCV 2025',  color: 'var(--color-ye)' },
  { key: 'grounding_dino', abbr: 'GD', paper: 'ECCV 2024',  color: 'var(--color-gd)' },
  { key: 'grounded_sam',   abbr: 'GS', paper: 'arXiv 2024', color: 'var(--color-gs)' },
]

export default function FeatureMatrix() {
  return (
    <div style={{ overflowX: 'auto' }}>
      <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.875rem' }}>
        <thead>
          <tr style={{ borderBottom: '1px solid var(--border)' }}>
            <th style={{
              padding: '12px 16px', textAlign: 'left',
              color: 'var(--text-muted)', fontWeight: 500,
              fontFamily: 'DM Sans', fontSize: '0.8rem',
              width: '42%',
            }}>
              Fitur
            </th>
            {MODEL_COLS.map(m => (
              <th key={m.key} style={{
                padding: '12px 8px', textAlign: 'center',
                fontFamily: 'Space Mono', fontWeight: 700,
                color: m.color, fontSize: '0.8rem',
                minWidth: '80px',
              }}>
                <div>{m.abbr}</div>
                <div style={{ fontSize: '0.65rem', color: 'var(--text-muted)', fontWeight: 400, marginTop: '2px' }}>
                  {m.paper}
                </div>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {FEATURES.map((feat, idx) => (
            <FeatureRow
              key={feat.key}
              feat={feat}
              isLast={idx === FEATURES.length - 1}
            />
          ))}
        </tbody>
      </table>
    </div>
  )
}

// ── Pisah jadi komponen tersendiri agar useState per-baris ────────────────────

function FeatureRow({ feat, isLast }) {
  const [showTooltip, setShowTooltip] = useState(false)

  return (
    <tr style={{
      borderBottom: isLast ? 'none' : '1px solid var(--border)',
      background: 'transparent',
      transition: 'background 0.15s',
    }}
      onMouseEnter={e => e.currentTarget.style.background = 'var(--bg-elevated)'}
      onMouseLeave={e => e.currentTarget.style.background = 'transparent'}
    >
      {/* Label + icon tooltip */}
      <td style={{ padding: '11px 16px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span style={{ color: 'var(--text-primary)', fontSize: '0.875rem' }}>
            {feat.label}
          </span>

          {/* Info icon dengan tooltip React state */}
          <div
            style={{ position: 'relative', display: 'inline-flex', alignItems: 'center' }}
            onMouseEnter={() => setShowTooltip(true)}
            onMouseLeave={() => setShowTooltip(false)}
          >
            {/* Ikon ⓘ */}
            <span style={{
              display: 'inline-flex', alignItems: 'center', justifyContent: 'center',
              width: '16px', height: '16px', borderRadius: '50%',
              border: `1px solid ${showTooltip ? 'var(--color-yw)' : 'var(--text-muted)'}`,
              fontSize: '0.6rem',
              color: showTooltip ? 'var(--color-yw)' : 'var(--text-muted)',
              cursor: 'pointer',
              userSelect: 'none',
              flexShrink: 0,
              fontFamily: 'serif',
              fontStyle: 'italic',
              lineHeight: 1,
              transition: 'border-color 0.15s, color 0.15s',
            }}>
              i
            </span>

            {/* Tooltip box */}
            {showTooltip && (
              <div style={{
                position: 'absolute',
                left: 'calc(100% + 10px)',
                top: '50%',
                transform: 'translateY(-50%)',
                background: '#1C2538',
                border: '1px solid var(--border)',
                borderRadius: '8px',
                padding: '10px 13px',
                fontSize: '0.78rem',
                color: 'var(--text-muted)',
                lineHeight: 1.6,
                width: '290px',
                whiteSpace: 'normal',
                zIndex: 100,
                boxShadow: '0 8px 32px rgba(0,0,0,0.5)',
                pointerEvents: 'none',
              }}>
                {/* Highlight kata kunci */}
                <TooltipContent text={feat.tooltip} />

                {/* Panah box */}
                <div style={{
                  position: 'absolute',
                  left: '-5px',
                  top: '50%',
                  transform: 'translateY(-50%) rotate(45deg)',
                  width: '8px', height: '8px',
                  background: '#1C2538',
                  borderLeft: '1px solid var(--border)',
                  borderBottom: '1px solid var(--border)',
                }} />
              </div>
            )}
          </div>
        </div>
      </td>

      {/* Nilai per model */}
      {MODEL_COLS.map(m => (
        <td key={m.key} style={{ padding: '11px 8px', textAlign: 'center' }}>
          {feat.values[m.key] ? (
            <span style={{ fontSize: '1.05rem' }}>✅</span>
          ) : (
            <span style={{ fontSize: '1.05rem' }}>❌</span>
          )}
        </td>
      ))}
    </tr>
  )
}

// Render tooltip dengan teks biasa, highlight teks dalam tanda petik
function TooltipContent({ text }) {
  // Split pada tanda petik " dan highlight
  const parts = text.split(/(".*?")/)
  return (
    <span>
      {parts.map((part, i) =>
        part.startsWith('"') && part.endsWith('"') ? (
          <span key={i} style={{ color: 'var(--color-yw)', fontStyle: 'normal' }}>
            {part}
          </span>
        ) : (
          <span key={i}>{part}</span>
        )
      )}
    </span>
  )
}
