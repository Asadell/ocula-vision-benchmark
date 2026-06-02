# backend/main.py
"""
Guidio Vision Benchmark — FastAPI Backend
Entry point: inisialisasi app, load semua model, daftarkan router.
"""

import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from loguru import logger

load_dotenv()

# ── Services ──────────────────────────────────────────────────────────────────
from services.yolo_world_service import YOLOWorldService
from services.yoloe_service import YOLOEService
from services.grounding_dino_service import GroundingDINOService
from services.grounded_sam_service import GroundedSAMService
from services.anthropic_service import AnthropicService

# ── Routers ───────────────────────────────────────────────────────────────────
from routers.yolo_world import router as yolo_world_router
from routers.yoloe import router as yoloe_router
from routers.grounding_dino import router as grounding_dino_router
from routers.grounded_sam import router as grounded_sam_router
from routers.compare import router as compare_router
from routers.video_stream import router as video_stream_router


# ── Env helpers ───────────────────────────────────────────────────────────────
def _bool(key: str, default: bool = True) -> bool:
    return os.getenv(key, str(default)).lower() in ("true", "1", "yes")


def _str(key: str, default: str) -> str:
    return os.getenv(key, default)


# ── Lifespan (startup / shutdown) ─────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load semua model saat startup, cleanup saat shutdown."""
    logger.info("=" * 60)
    logger.info("  Guidio Vision Benchmark — Starting Up")
    logger.info("=" * 60)

    services: dict = {}

    # 2. YOLO-World
    if _bool("LOAD_YOLO_WORLD"):
        yw = YOLOWorldService(
            model_size=_str("YOLO_WORLD_SIZE", "l"),
            confidence=float(os.getenv("DEFAULT_CONFIDENCE", "0.30")),
            device=_str("DEVICE", "auto"),
        )
        yw.load()
        services["yolo_world"] = yw
    else:
        logger.warning("YOLO-World dilewati (LOAD_YOLO_WORLD=false)")

    # 3. YOLOE
    if _bool("LOAD_YOLOE"):
        ye = YOLOEService(
            model_size=_str("YOLOE_SIZE", "l"),
            device=_str("DEVICE", "auto"),
        )
        ye.load()
        services["yoloe"] = ye
    else:
        logger.warning("YOLOE dilewati (LOAD_YOLOE=false)")

    # 4. Grounding DINO
    if _bool("LOAD_GROUNDING_DINO"):
        gd = GroundingDINOService(
            config_path=_str("GDINO_CONFIG", "weights/GroundingDINO_SwinT_OGC.py"),
            weights_path=_str("GDINO_WEIGHTS", "weights/groundingdino_swint_ogc.pth"),
            box_threshold=float(os.getenv("BOX_THRESHOLD", "0.35")),
            text_threshold=float(os.getenv("TEXT_THRESHOLD", "0.25")),
            device=_str("DEVICE", "auto"),
        )
        gd.load()
        services["grounding_dino"] = gd
    else:
        logger.warning("Grounding DINO dilewati (LOAD_GROUNDING_DINO=false)")

    # 5. Grounded-SAM (paling berat, load terakhir)
    if _bool("LOAD_GROUNDED_SAM"):
        gs = GroundedSAMService(
            gdino_config=_str("GDINO_CONFIG", "weights/GroundingDINO_SwinT_OGC.py"),
            gdino_weights=_str("GDINO_WEIGHTS", "weights/groundingdino_swint_ogc.pth"),
            sam_weights=_str("SAM_WEIGHTS", "weights/sam_vit_b_01ec64.pth"),
            sam_type=_str("SAM_TYPE", "vit_b"),
            device=_str("DEVICE", "auto"),
        )
        gs.load()
        services["grounded_sam"] = gs
    else:
        logger.warning("Grounded-SAM dilewati (LOAD_GROUNDED_SAM=false)")

    # Simpan ke app.state agar bisa diakses dari router
    app.state.services = services
    app.state.video_path = _str("VIDEO_PATH", "vid/video.mp4")

    # Anthropic Claude Haiku — untuk narasi describe-scene
    # Tidak membutuhkan download model, langsung pakai API
    anthropic_svc = AnthropicService()
    app.state.anthropic = anthropic_svc
    if anthropic_svc.available:
        logger.success("Anthropic Claude Haiku siap (narasi describe-scene aktif)")
    else:
        logger.warning("Anthropic tidak aktif — set ANTHROPIC_API_KEY di .env")

    loaded = [k for k, v in services.items() if getattr(v, "loaded", True)]
    logger.success(f"Model yang berhasil di-load: {loaded}")
    logger.info("=" * 60)

    yield  # ← aplikasi berjalan di sini

    logger.info("Shutting down Guidio Vision Benchmark...")


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Guidio Vision Benchmark API",
    description=(
        "Backend untuk membandingkan 4 model open-source vision: "
        "YOLO-World, YOLOE, Grounding DINO, dan Grounded-SAM "
        "untuk aplikasi navigasi tunanetra Guidio."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — izinkan frontend React
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        os.getenv("FRONTEND_URL", "http://localhost:5173"),
        "http://localhost:3000",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Daftarkan router ──────────────────────────────────────────────────────────
app.include_router(yolo_world_router)
app.include_router(yoloe_router)
app.include_router(grounding_dino_router)
app.include_router(grounded_sam_router)
app.include_router(compare_router)
app.include_router(video_stream_router)


# ── Root endpoints ─────────────────────────────────────────────────────────────
@app.get("/")
async def root():
    return {
        "app": "Guidio Vision Benchmark",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": {
            "yolo_world": "/api/yolo-world",
            "yoloe": "/api/yoloe",
            "grounding_dino": "/api/grounding-dino",
            "grounded_sam": "/api/grounded-sam",
            "compare": "/api/compare",
            "stream": "/ws/stream",
            "health": "/health",
        },
    }


@app.get("/health")
async def health():
    """Status semua model yang di-load."""
    services = getattr(app.state, "services", {})

    try:
        import torch
        gpu_available = torch.cuda.is_available()
        device_name = torch.cuda.get_device_name(0) if gpu_available else "CPU only"
    except Exception:
        gpu_available = False
        device_name = "CPU only"

    models_status = []
    for name, svc in services.items():
        models_status.append({
            "name": name,
            "loaded": getattr(svc, "loaded", True),
            "device": getattr(svc, "device", "unknown"),
        })

    return {
        "status": "ok",
        "timestamp": time.time(),
        "gpu_available": gpu_available,
        "device_name": device_name,
        "models": models_status,
        "video_path": getattr(app.state, "video_path", ""),
    }


@app.get("/api/models/status")
async def models_status():
    """Status ringkas setiap model untuk ditampilkan di frontend."""
    services = getattr(app.state, "services", {})
    result = {}
    for name, svc in services.items():
        if name == "llm":
            continue
        loaded = getattr(svc, "loaded", False)
        features = svc.get_features() if loaded else {}
        result[name] = {
            "loaded": loaded,
            "name": features.get("name", name),
            "paper": features.get("paper", ""),
            "repo": features.get("repo", ""),
            "features": features.get("features", {}),
            "guidio_layer": features.get("guidio_layer", ""),
        }
    return result