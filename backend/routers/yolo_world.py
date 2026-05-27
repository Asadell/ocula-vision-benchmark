# backend/routers/yolo_world.py
from fastapi import APIRouter, File, UploadFile, Form, HTTPException, Request
from typing import Optional

from utils.image_utils import bytes_to_numpy, encode_image_base64, draw_detections

router = APIRouter(prefix="/api/yolo-world", tags=["YOLO-World"])


def get_service(request: Request):
    svc = request.app.state.services.get("yolo_world")
    if svc is None or not svc.loaded:
        raise HTTPException(503, "YOLO-World belum di-load atau gagal load.")
    return svc


@router.get("/info")
async def get_info(request: Request):
    """Info dan fitur YOLO-World."""
    svc = request.app.state.services.get("yolo_world")
    loaded = svc is not None and svc.loaded
    features = svc.get_features() if loaded else {}
    return {"loaded": loaded, **features}


@router.post("/detect")
async def detect(
    request: Request,
    file: UploadFile = File(...),
    prompt: Optional[str] = Form(None),
    confidence: float = Form(0.30),
    annotate: bool = Form(True),
):
    """
    Deteksi objek dengan YOLO-World menggunakan text prompt.

    Prompt: category names dipisah koma.
    Contoh: "person, motorcycle, hole, stairs"
    Kosongkan untuk pakai vocabulary default Guidio.

    KEUNGGULAN: real-time (~30-50 FPS di GPU), re-param zero overhead.
    TRADE-OFF: tidak bisa kalimat kompleks, tidak ada segmentasi.
    """
    svc = get_service(request)

    img_bytes = await file.read()
    frame = bytes_to_numpy(img_bytes)

    custom = [p.strip() for p in prompt.split(",") if p.strip()] if prompt else None
    detections = svc.detect(frame, custom_prompt=custom, confidence=confidence)

    annotated_b64 = None
    if annotate and detections:
        annotated = draw_detections(frame, detections)
        annotated_b64 = encode_image_base64(annotated)

    return {
        "model": "yolo-world",
        "detections": detections,
        "total_count": len(detections),
        "inference_time_ms": detections[0]["inference_ms"] if detections else 0,
        "prompt_used": custom or "guidio_default",
        "image_annotated_base64": annotated_b64,
    }


@router.post("/detect-image-prompt")
async def detect_image_prompt(
    request: Request,
    frame_file: UploadFile = File(..., description="Frame target"),
    ref_file: UploadFile = File(..., description="Gambar referensi objek"),
    confidence: float = Form(0.20),
):
    """
    Deteksi menggunakan IMAGE PROMPT (YOLO-World v2.1).
    Upload gambar referensi → deteksi objek serupa di frame.

    INI FITUR UNIK YOLO-World v2.1 dibanding YOLO biasa.
    Contoh: foto contoh motor → cari motor serupa di frame kamera.
    """
    svc = get_service(request)

    frame_bytes = await frame_file.read()
    ref_bytes = await ref_file.read()

    frame = bytes_to_numpy(frame_bytes)
    ref = bytes_to_numpy(ref_bytes)

    detections = svc.detect_with_image_prompt(frame, ref)

    annotated_b64 = None
    if detections:
        annotated = draw_detections(frame, detections)
        annotated_b64 = encode_image_base64(annotated)

    return {
        "model": "yolo-world",
        "prompt_mode": "image",
        "detections": detections,
        "total_count": len(detections),
        "image_annotated_base64": annotated_b64,
        "note": "YOLO-World v2.1: deteksi berdasarkan gambar referensi",
    }


@router.post("/describe-scene")
async def describe_scene(
    request: Request,
    file: UploadFile = File(...),
):
    """
    Deskripsi scene menggunakan YOLO-World + Claude API.
    Menggabungkan deteksi cepat YOLO dengan narasi natural LLM.
    """
    svc = get_service(request)
    llm_svc = request.app.state.services.get("llm")

    img_bytes = await file.read()
    frame = bytes_to_numpy(img_bytes)

    detections = svc.detect(frame)

    narration = "Tidak ada objek terdeteksi."
    if detections:
        if llm_svc and llm_svc.loaded:
            narration = llm_svc.generate_scene_narration(detections)
        else:
            parts = [
                f"{d['label_id']} {d['distance_meter']:.1f}m di {d['direction']}"
                for d in detections[:5]
                if d["distance_meter"] <= 4
            ]
            narration = "Di sekitar Anda: " + "; ".join(parts) + "." if parts else narration

    return {
        "model": "yolo-world",
        "detections": detections[:8],
        "total_count": len(detections),
        "scene_narration": narration,
    }