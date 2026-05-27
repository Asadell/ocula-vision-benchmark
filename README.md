# 🦯 Guidio Vision Benchmark

Eksperimen perbandingan **4 open-source vision model** untuk aplikasi navigasi tunanetra Guidio.
Setiap model diuji langsung dari browser — pilih model, upload gambar/video/webcam, dan bandingkan hasilnya.

---

## 📁 Struktur Folder

```
/home/opensource/
│
├── README.md                    ← dokumen ini
│
├── vid/
│   └── video.mp4               ← video sample kamu (taruh di sini)
│
├── backend/                    ← FastAPI Python backend
│   ├── main.py                 ← entry point FastAPI
│   ├── requirements.txt        ← semua dependency Python
│   ├── .env                    ← API keys (JANGAN di-commit)
│   ├── .env.example            ← template .env
│   │
│   ├── routers/
│   │   ├── yolo_world.py       ← endpoint YOLO-World
│   │   ├── yoloe.py            ← endpoint YOLOE
│   │   ├── grounding_dino.py   ← endpoint Grounding DINO
│   │   ├── grounded_sam.py     ← endpoint Grounded-SAM
│   │   ├── compare.py          ← endpoint perbandingan semua model
│   │   └── video_stream.py     ← endpoint WebSocket untuk stream
│   │
│   ├── services/
│   │   ├── yolo_world_service.py
│   │   ├── yoloe_service.py
│   │   ├── grounding_dino_service.py
│   │   ├── grounded_sam_service.py
│   │   └── llm_service.py      ← Claude API untuk describe scene
│   │
│   ├── models/
│   │   └── schemas.py          ← Pydantic schemas request/response
│   │
│   └── utils/
│       ├── image_utils.py      ← decode/encode gambar
│       ├── video_utils.py      ← handle video frame
│       └── camera_utils.py     ← validasi kamera
│
├── frontend/                   ← React app (setup sendiri)
│   ├── package.json
│   ├── src/
│   │   ├── App.jsx
│   │   ├── pages/
│   │   │   ├── Home.jsx        ← pilih model + fitur
│   │   │   ├── Compare.jsx     ← tabel perbandingan
│   │   │   └── Demo.jsx        ← demo interaktif
│   │   ├── components/
│   │   │   ├── ModelCard.jsx
│   │   │   ├── FeatureMatrix.jsx
│   │   │   ├── VideoInput.jsx
│   │   │   └── DetectionResult.jsx
│   │   └── api/
│   │       └── client.js       ← axios/fetch ke backend
│   └── ...
│
└── docs/
    ├── model_comparison.md     ← perbandingan teknis lengkap
    └── api_reference.md        ← dokumentasi endpoint
```

---

## 🤖 4 Model yang Dibandingkan

| Model | Paper | Kecepatan | Segmentasi | Kalimat Kompleks |
|-------|-------|-----------|------------|-----------------|
| **YOLO-World** | CVPR 2024 | ⚡⚡⚡ Realtime | ❌ | ❌ |
| **YOLOE** | ICCV 2025 | ⚡⚡ Fast | ✅ | ❌ |
| **Grounding DINO** | arXiv 2023 | ⚡ Moderate | ❌ | ✅ |
| **Grounded-SAM** | arXiv 2024 | 🐢 Slow | ✅ Pixel-perfect | ✅ |

---

## 🚀 Quick Start

### 1. Clone / Pindah ke folder project

```bash
cd /home/opensource
```

### 2. Setup Python Backend

```bash
cd backend

# Buat virtual environment
python3 -m venv venv
source venv/bin/activate

# Install semua dependency
pip install -r requirements.txt

# Copy dan isi .env
cp .env.example .env
nano .env   # isi ANTHROPIC_API_KEY kamu
```

### 3. Download Model Weights

```bash
# Jalankan script download otomatis
python utils/download_models.py
```

Script ini akan download:
- YOLO-World-L weights (~277MB)
- YOLOE-v8-L-seg weights (~100MB)
- Grounding DINO SwinT weights (~341MB)
- SAM ViT-B weights (~375MB) ← pilih B bukan H biar lebih cepat di laptop

> ⚠️ Total sekitar ~1GB. Butuh waktu dan internet stabil.

### 4. Jalankan Backend

```bash
# Pastikan masih di dalam venv
source venv/bin/activate

# Jalankan FastAPI
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Backend jalan di: `http://localhost:8000`
Swagger docs di: `http://localhost:8000/docs`

### 5. Setup Frontend React (kamu yang setup)

```bash
cd ../frontend

# Inisialisasi project React (jika folder masih kosong)
pnpm create vite@latest . --template react

# Install dependencies
pnpm install

# Jalankan dev server
pnpm run dev
```

Frontend jalan di: `http://localhost:5173`

---

## 🎮 Fitur yang Bisa Dicoba di Frontend

### Per-Model Demo

Setiap model punya halaman demo sendiri dengan fitur:

| Fitur | YW | YOLOE | GDINO | GSAM |
|-------|----|-------|-------|------|
| Upload Gambar | ✅ | ✅ | ✅ | ✅ |
| Pakai Webcam | ✅ | ✅ | ✅ | ✅ |
| Pakai Video file | ✅ | ✅ | ✅ | ✅ |
| Text Prompt | ✅ | ✅ | ✅ | ✅ |
| Visual Prompt | ✅ (v2.1) | ✅ | ❌ | ❌ |
| Prompt-Free | ❌ | ✅ | ❌ | ❌ |
| Segmentasi | ❌ | ✅ | ❌ | ✅ |
| Describe Scene (LLM) | ✅ | ✅ | ✅ | ✅ |
| Estimasi Jarak | ✅ | ✅ | ✅ | ✅ |
| Pesan TTS Guidio | ✅ | ✅ | ✅ | ✅ |

### Halaman Perbandingan

- Tabel fitur lengkap (checklist visual)
- Upload 1 gambar → diproses oleh semua 4 model sekaligus → compare hasilnya
- Benchmark waktu inference per model

---

## 🔌 API Endpoints

Backend FastAPI menyediakan endpoint berikut:

```
POST /api/yolo-world/detect          ← deteksi dengan YOLO-World
POST /api/yoloe/detect               ← deteksi + segmentasi YOLOE
POST /api/yoloe/detect-prompt-free   ← YOLOE tanpa prompt
POST /api/grounding-dino/detect      ← deteksi Grounding DINO
POST /api/grounding-dino/describe    ← deskripsi scene
POST /api/grounded-sam/analyze       ← deteksi + segmentasi pixel
POST /api/compare/all                ← semua model sekaligus

WS   /ws/stream/{model_name}         ← WebSocket stream realtime
WS   /ws/webcam/{model_name}         ← WebSocket webcam

GET  /api/models/status              ← cek model mana yang loaded
GET  /api/health                     ← health check
```

Dokumentasi lengkap: lihat `docs/api_reference.md`

---

## 🔑 Environment Variables

Buat file `.env` di folder `backend/`:

```env
# Anthropic API (untuk describe scene)
ANTHROPIC_API_KEY=sk-ant-xxxxx

# Path ke video sample
VIDEO_PATH=/home/opensource/vid/video.mp4

# Model yang mau di-load saat startup (bisa pilih subset biar hemat RAM)
LOAD_YOLO_WORLD=true
LOAD_YOLOE=true
LOAD_GROUNDING_DINO=true
LOAD_GROUNDED_SAM=true

# Confidence threshold
DEFAULT_CONFIDENCE=0.30

# CORS origin untuk frontend
FRONTEND_URL=http://localhost:5173
```

---

## 🐛 Troubleshooting

### Import error `_C` pada Grounding DINO

```bash
# Re-install dengan CUDA yang benar
export CUDA_HOME=/usr/local/cuda
pip install -e GroundingDINO/ --no-build-isolation
```

### Webcam tidak terdeteksi di Fedora

```bash
# Cek device
ls /dev/video*

# Pastikan user ada di grup video
sudo usermod -a -G video $USER
# Logout dan login lagi
```

### Model terlalu lambat di CPU

Tambahkan di `.env`:
```env
LOAD_GROUNDED_SAM=false   # skip model paling berat
```

Dan di YOLO-World, gunakan model S (kecil) via `.env`:
```env
YOLO_WORLD_SIZE=s
```

### Out of Memory

```env
# Di .env, nonaktifkan model yang berat
LOAD_GROUNDED_SAM=false
LOAD_GROUNDING_DINO=false
```

---

## 📋 System Requirements

| Komponen | Minimum | Rekomendasi |
|----------|---------|-------------|
| RAM | 8 GB | 16 GB |
| GPU VRAM | - (CPU mode) | 6 GB+ |
| Storage | 3 GB | 5 GB |
| Python | 3.10+ | 3.11 |
| Node.js | 18+ | 20+ |
| OS | Linux | Fedora/Ubuntu |

> Semua model bisa jalan di **CPU only** tapi akan lambat.
> YOLO-World dan YOLOE masih cukup usable di CPU (~3-8 FPS).
> Grounding DINO dan Grounded-SAM sangat lambat tanpa GPU.

---

## 📖 Konteks Proyek

Proyek ini adalah bagian dari pengembangan **Guidio** — aplikasi navigasi untuk tunanetra berbasis Android + FastAPI. Eksperimen ini bertujuan menemukan kombinasi model yang paling tepat untuk:

- **Deteksi rintangan real-time** (< 100ms)
- **Deskripsi scene** (on-demand)
- **Segmentasi area berbahaya** (background process)

Hasil eksperimen ini akan digunakan untuk menentukan arsitektur final Guidio.

---

*Dibuat oleh Tim Guidio — PENS 2026*