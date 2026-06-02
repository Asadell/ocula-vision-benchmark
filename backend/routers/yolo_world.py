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
    focal_length: Optional[float] = Form(None),
):
    """
    Deteksi objek dengan YOLO-World menggunakan text prompt.

    Prompt: category names dipisah koma.
    Contoh: "person, motorcycle, hole, stairs"
    Kosongkan untuk pakai vocabulary default Guidio.

    KEUNGGULAN: real-time (~30-50 FPS di GPU), re-param zero overhead.
    TRADE-OFF: tidak bisa kalimat kompleks, tidak ada segmentasi.

    focal_length: override estimasi jarak (pixel). Default=615.
                  Dapatkan dari endpoint /api/yoloe/calibrate.
    """
    svc = get_service(request)

    img_bytes = await file.read()
    frame = bytes_to_numpy(img_bytes)

    custom = [p.strip() for p in prompt.split(",") if p.strip()] if prompt else None
    detections = svc.detect(frame, custom_prompt=custom, confidence=confidence, focal_length=focal_length)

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
    focal_length: Optional[float] = Form(None),
):
    """
    Deteksi menggunakan IMAGE PROMPT (YOLO-World v2.1, Simplified Mode).

    Catatan: Ultralytics YOLOWorld image prompt API masih beta.
    Saat ini menggunakan text vocabulary fallback.
    """
    svc = get_service(request)

    frame_bytes = await frame_file.read()
    ref_bytes = await ref_file.read()

    frame = bytes_to_numpy(frame_bytes)
    ref = bytes_to_numpy(ref_bytes)

    # detect_with_image_prompt sekarang return Dict
    result = svc.detect_with_image_prompt(frame, ref, confidence=confidence, focal_length=focal_length)
    detections = result.get("detections", [])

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
        "image_prompt_note": result.get("image_prompt_note"),
        "note": "YOLO-World image prompt (simplified mode)",
    }


@router.post("/describe-scene")
async def describe_scene(
    request: Request,
    file: UploadFile = File(...),
    use_vision: bool = Form(False),
):
    """
    Deskripsi scene menggunakan YOLO-World + Claude Haiku (Anthropic).

    YOLO-World mendeteksi objek → Claude Haiku generate narasi bahasa Indonesia
    yang natural untuk tunanetra (menggantikan HuggingFace model download).

    use_vision=True: kirim gambar langsung ke Claude (lebih akurat, +token)
    use_vision=False: hanya kirim teks deteksi ke Claude (lebih cepat, default)
    """
    svc = get_service(request)
    anthropic_svc = getattr(request.app.state, "anthropic", None)

    img_bytes = await file.read()
    frame = bytes_to_numpy(img_bytes)

    detections = svc.detect(frame)

    # Generate narasi via Claude Haiku
    if anthropic_svc and anthropic_svc.available:
        if use_vision:
            # Vision mode: kirim gambar langsung ke Claude
            from utils.image_utils import encode_image_base64
            img_b64 = encode_image_base64(frame)
            narration = anthropic_svc.describe_scene_with_image(
                image_base64=img_b64,
                detections=detections,
                model_name="YOLO-World",
            )
        else:
            # Text mode: hanya kirim hasil deteksi
            narration = anthropic_svc.describe_scene(
                detections=detections,
                model_name="YOLO-World",
            )
        narration_source = "claude-haiku-4-5"
    else:
        # Fallback sederhana jika API key tidak ada
        parts = [
            f"{d['label_id']} {d['distance_meter']:.1f}m di {d['direction']}"
            for d in detections[:5]
            if d["distance_meter"] <= 4
        ]
        narration = "Di sekitar Anda: " + "; ".join(parts) + "." if parts else "Area aman."
        narration_source = "simple_fallback"

    return {
        "model": "yolo-world",
        "narration_source": narration_source,
        "detections": detections[:8],
        "total_count": len(detections),
        "scene_narration": narration,
    }