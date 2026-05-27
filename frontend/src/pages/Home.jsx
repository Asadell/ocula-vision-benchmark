// src/pages/Home.jsx
import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { useNavigate } from 'react-router-dom'
import { ArrowRight, Zap, BarChart2, Radio } from 'lucide-react'
import { getHealth, getModelsStatus } from '../lib/api.js'
import { MODEL_META, MODEL_KEYS } from '../lib/constants.js'
import FeatureMatrix from '../components/ui/FeatureMatrix.jsx'
import { LoadingOverlay } from '../components/ui/LoadingSpinner.jsx'

export default function Home() {
  const navigate = useNavigate()

  const { data: health, isLoading: healthLoading } = useQuery({
    queryKey: ['health'],
    queryFn: getHealth,
    refetchInterval: 10_000,
    retry: false,
  })

  const { data: modelsStatus } = useQuery({
    queryKey: ['models-status'],
    queryFn: getModelsStatus,
    retry: false,
  })

  return (
    <div className="animate-fade-in" style={{ display: 'flex', flexDirection: 'column', gap: '3.5rem' }}>
      {/* Hero */}
      <div style={{ textAlign: 'center', paddingTop: '4rem' }}>
        <div style={{
          display: 'inline-block', padding: '4px 14px', borderRadius: '99px',
          background: 'rgba(59, 130, 246, 0.12)', border: '1px solid rgba(59, 130, 246, 0.3)',
          fontSize: '0.78rem', color: 'var(--color-yw)', marginBottom: '1.25rem',
          fontFamily: 'Space Mono',
        }}>
          🦯 Ocula AI Navigation Research
        </div>
        <h1 style={{ fontSize: 'clamp(2.5rem, 5vw, 3.5rem)', marginBottom: '1rem', lineHeight: 1.2 }}>
          Vision Benchmark
        </h1>
        <p style={{ fontSize: '1.1rem', color: 'var(--text-muted)', maxWidth: '600px', margin: '0 auto 2.5rem', lineHeight: 1.6 }}>
          Bandingkan 4 model AI open-source untuk menemukan solusi terbaik
          deteksi rintangan navigasi tunanetra.
        </p>
        <div className="flex items-center justify-center gap-3 flex-wrap">
          <Link to="/compare">
            <button className="btn btn-primary" style={{ padding: '0.6rem 1.5rem', fontSize: '0.9rem' }}>
              <BarChart2 size={16} /> Compare Semua Model
            </button>
          </Link>
          <Link to="/stream">
            <button className="btn btn-ghost" style={{ padding: '0.6rem 1.5rem', fontSize: '0.9rem' }}>
              <Radio size={16} /> Live Stream <ArrowRight size={14} />
            </button>
          </Link>
        </div>
      </div>

      {/* Model Status Cards */}
      <section>
        <h2 style={{ fontSize: '0.875rem', color: 'var(--text-muted)', marginBottom: '1rem', fontFamily: 'Space Mono' }}>
          // STATUS MODEL
        </h2>
        {healthLoading ? (
          <LoadingOverlay text="Mengecek status backend..." />
        ) : (
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '1rem' }}>
            {MODEL_KEYS.map(key => {
              const meta = MODEL_META[key]
              const status = modelsStatus?.[key]
              const loaded = status?.loaded ?? false

              return (
                <div
                  key={key}
                  className="card flex flex-col"
                  style={{
                    padding: '1.5rem',
                    borderColor: loaded ? `${meta.color}40` : 'var(--border)',
                    transition: 'all 0.2s',
                    cursor: 'pointer',
                    height: '100%',
                  }}
                  onClick={() => navigate(meta.route)}
                  onMouseEnter={e => e.currentTarget.style.transform = 'translateY(-2px)'}
                  onMouseLeave={e => e.currentTarget.style.transform = 'none'}
                >
                  {/* Header */}
                  <div className="flex items-center justify-between mb-3">
                    <div style={{
                      width: '8px', height: '8px', borderRadius: '50%',
                      background: loaded ? meta.color : 'var(--text-muted)',
                      boxShadow: loaded ? `0 0 6px ${meta.color}` : 'none',
                    }} />
                    <span style={{
                      fontSize: '0.7rem', color: 'var(--text-muted)',
                      fontFamily: 'Space Mono',
                    }}>
                      {meta.paper}
                    </span>
                  </div>

                  <div style={{ fontWeight: 700, fontSize: '1rem', color: 'var(--text-primary)', marginBottom: '4px' }}>
                    {meta.name}
                  </div>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginBottom: '1rem', lineHeight: 1.4 }}>
                    {meta.tagline}
                  </div>

                  {/* Status badge */}
                  <div style={{
                    display: 'inline-flex', alignItems: 'center', gap: '5px',
                    fontSize: '0.72rem', fontWeight: 600,
                    color: loaded ? meta.color : 'var(--text-muted)',
                    background: loaded ? `${meta.color}18` : 'var(--bg-elevated)',
                    padding: '4px 12px', borderRadius: '99px',
                    border: `1px solid ${loaded ? meta.color + '40' : 'var(--border)'}`,
                    marginBottom: '1.5rem',
                    width: 'fit-content',
                  }}>
                    <span>{loaded ? '●' : '○'}</span>
                    {loaded ? 'Loaded' : 'Not Loaded'}
                  </div>

                  <div style={{ marginTop: 'auto' }}>
                    <button
                      className="btn"
                      style={{
                        width: '100%', justifyContent: 'center',
                        background: `${meta.color}18`,
                        color: meta.color,
                        border: `1px solid ${meta.color}30`,
                        fontSize: '0.85rem',
                        padding: '0.6rem 1rem',
                      }}
                    >
                      Coba →
                    </button>
                  </div>
                </div>
              )
            })}
          </div>
        )}
      </section>

      {/* Feature Matrix */}
      <section>
        <h2 style={{ fontSize: '0.875rem', color: 'var(--text-muted)', marginBottom: '1rem', fontFamily: 'Space Mono' }}>
          // PERBANDINGAN FITUR
        </h2>
        <div className="card" style={{ overflow: 'hidden' }}>
          <FeatureMatrix featuresData={null} />
        </div>
      </section>

      {/* Quick actions */}
      <section style={{
        display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))',
        gap: '1rem',
      }}>
        <QuickCard
          icon={<BarChart2 size={20} color="var(--color-yw)" />}
          title="Compare Semua Model"
          desc="Upload satu gambar → jalankan keempat model → bandingkan hasilnya side-by-side"
          to="/compare"
          color="var(--color-yw)"
        />
        <QuickCard
          icon={<Radio size={20} color="var(--color-ye)" />}
          title="Live Stream"
          desc="Real-time detection dari webcam atau video.mp4 menggunakan model pilihan Anda"
          to="/stream"
          color="var(--color-ye)"
        />
        <QuickCard
          icon={<Zap size={20} color="var(--color-gd)" />}
          title="Complex Query"
          desc="Coba Grounding DINO dengan kalimat kompleks — fitur yang tidak dimiliki YOLO"
          to="/grounding-dino"
          color="var(--color-gd)"
        />
      </section>

      {/* GPU/Server info */}
      {health && (
        <div className="card-elevated" style={{ padding: '1rem 1.25rem' }}>
          <div className="flex items-center gap-3 flex-wrap" style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
            <span>🖥️ {health.device_name || 'CPU only'}</span>
            <span style={{ color: 'var(--border)' }}>|</span>
            <span>GPU: {health.gpu_available ? <span style={{ color: 'var(--color-info)' }}>Available</span> : 'Not available'}</span>
            <span style={{ color: 'var(--border)' }}>|</span>
            <span>Video: <code style={{ color: 'var(--text-primary)', fontSize: '0.75rem' }}>{health.video_path || '-'}</code></span>
          </div>
        </div>
      )}
    </div>
  )
}

function QuickCard({ icon, title, desc, to, color }) {
  return (
    <Link to={to} style={{ textDecoration: 'none' }}>
      <div
        className="card"
        style={{ padding: '1.25rem', height: '100%', transition: 'all 0.2s', cursor: 'pointer' }}
        onMouseEnter={e => { e.currentTarget.style.transform = 'translateY(-2px)'; e.currentTarget.style.borderColor = `${color}40` }}
        onMouseLeave={e => { e.currentTarget.style.transform = 'none'; e.currentTarget.style.borderColor = 'var(--border)' }}
      >
        <div style={{ marginBottom: '0.75rem' }}>{icon}</div>
        <div style={{ fontWeight: 600, fontSize: '0.95rem', marginBottom: '0.4rem' }}>{title}</div>
        <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', lineHeight: 1.5 }}>{desc}</div>
      </div>
    </Link>
  )
}
