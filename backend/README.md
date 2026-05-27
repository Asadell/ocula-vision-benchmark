# 🖥️ Backend — Ocula Vision Benchmark

FastAPI backend untuk menjalankan 4 model computer vision secara paralel.

---

## ⚠️ Persiapan Storage — BACA DULU SEBELUM INSTALL

> **Backend ini butuh ruang penyimpanan yang besar.** Pastikan kamu punya cukup ruang sebelum mulai install.

### Estimasi Kebutuhan Disk

| Komponen | Estimasi Ukuran | Keterangan |
|---|---|---|
| **Download dependencies** (pip) | ~3 GB | Diunduh saat `pip install -r requirements.txt` |
| **Installed dependencies** (venv) | ~6–7 GB | Ukuran setelah terinstall di folder `venv/` |
| **Model weights** (download otomatis saat pertama run) | ~4–6 GB | YOLO-World, YOLOE, Grounding DINO, Grounded-SAM |
| **Ruang kerja & cache** | ~1 GB | Cache pip, Hugging Face cache, temp files |
| **Total minimum** | **~12–15 GB** | Pastikan ada ruang segini di disk kamu |

> 💡 **Kenapa sebesar ini?**
> Dependensi terbesar adalah PyTorch + CUDA toolkit. PyTorch saja berukuran **532 MB** saat download dan butuh ~1.5 GB setelah terinstall. Ditambah library NVIDIA (cuDNN, cuBLAS, NCCL, dll.) yang totalnya ~2 GB lebih — karena semua komputasi AI berjalan di GPU.

---

## 🚀 Cara Setup

### 1. Prasyarat

- **OS**: Linux (direkomendasikan Ubuntu 22.04+)
- **Python**: 3.10 atau lebih baru
- **GPU**: NVIDIA GPU dengan CUDA 11.8+ (untuk inferensi model)
- **RAM**: Minimal 8 GB (16 GB direkomendasikan untuk jalankan semua model sekaligus)
- **Disk**: Minimal **15 GB** ruang kosong

### 2. Buat Virtual Environment

```bash
cd backend

# Buat virtual environment
python3 -m venv venv

# Aktifkan virtual environment
source venv/bin/activate  # Linux/Mac
# atau
venv\Scripts\activate     # Windows
```

### 3. Install Dependencies

> ⏳ Proses ini bisa memakan waktu **10–30 menit** tergantung kecepatan internet. Total yang diunduh sekitar **3 GB**.

```bash
pip install -r requirements.txt
```

Daftar paket besar yang akan diunduh:

| Paket | Ukuran Download |
|---|---|
| `torch` (PyTorch) | 532 MB |
| `nvidia-cublas` | 423 MB |
| `nvidia-cudnn-cu13` | 366 MB |
| `nvidia-cufft` | 214 MB |
| `nvidia-nccl-cu13` | 206 MB |
| `triton` | 202 MB |
| `nvidia-cusolver` | 201 MB |
| `nvidia-cusparselt-cu13` | 170 MB |
| `nvidia-cusparse` | 146 MB |
| `opencv-python` | 73 MB |
| `nvidia-curand` | 60 MB |
| `nvidia-nvshmem-cu13` | 60 MB |
| Sisanya (scipy, scikit-image, dll.) | ~300 MB |
| **Total** | **~3 GB** |

### 4. Setup Environment Variables

```bash
cp .env.example .env
# Edit .env sesuai konfigurasi kamu
```

### 5. Jalankan Server

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

---

## 📁 Struktur Folder

```
backend/
├── main.py              # Entry point FastAPI
├── requirements.txt     # Daftar dependencies
├── .env.example         # Template konfigurasi
├── routers/             # Endpoint per model
│   ├── yolo_world.py
│   ├── yoloe.py
│   ├── grounding_dino.py
│   ├── grounded_sam.py
│   └── compare.py
├── services/            # Business logic per model
│   ├── yolo_world_service.py
│   ├── yoloe_service.py
│   ├── grounding_dino_service.py
│   ├── grounded_sam_service.py
├── models/              # Folder model weights (auto-download)
└── utils/               # Helper functions
```

---

## 🧠 Model yang Digunakan

Model weights akan **diunduh secara otomatis** saat pertama kali server dijalankan dan model dipanggil.

| Model | Ukuran Weights | Sumber |
|---|---|---|
| YOLO-World | ~300 MB | Ultralytics |
| YOLOE | ~300 MB | Ultralytics |
| Grounding DINO | ~700 MB | Hugging Face |
| Grounded-SAM | ~2.5 GB | Hugging Face |

---

## 🔌 API Endpoints

Server berjalan di `http://localhost:8000`. Dokumentasi interaktif tersedia di:
- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`
