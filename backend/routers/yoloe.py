# backend/routers/yoloe.py
from fastapi import APIRouter, File, UploadFile, Form, HTTPException, Request
from typing import Optional

from utils.image_utils import bytes_to_numpy, encode_image_base64, draw_detections

router = APIRouter(prefix="/api/yoloe", tags=["YOLOE"])


def get_service(request: Request):
    svc = request.app.state.services.get("yoloe")
    if svc is None or not svc.loaded:
        raise HTTPException(503, "YOLOE belum di-load atau gagal load.")
    return svc


@router.get("/info")
async def get_info(request: Request):
    """Info dan fitur YOLOE."""
    svc = request.app.state.services.get("yoloe")
    loaded = svc is not None and svc.loaded
    features = svc.get_features() if loaded else {}
    return {"loaded": loaded, **features}


@router.post("/detect")
async def detect_text(
    request: Request,
    file: UploadFile = File(...),
    prompt: Optional[str] = Form(None),
    confidence: float = Form(0.30),
    annotate: bool = Form(True),
):
    """
    Deteksi + SEGMENTASI dengan YOLOE menggunakan text prompt.
    Berbeda dari YOLO-World: hasilnya menyertakan mask info (area %).
    
    Sangat berguna untuk: mengetahui seberapa BESAR lubang atau rintangan.
    """
    svc = get_service(request)

    img_bytes = await file.read()
    frame = bytes_to_numpy(img_bytes)

    custom_prompt = None
    if prompt and prompt.strip():
        custom_prompt = [p.strip() for p in prompt.split(",") if p.strip()]

    detections = svc.detect_with_text_prompt(frame, custom_prompt, confidence)

    annotated_b64 = None
    if annotate and detections:
        annotated = draw_detections(frame, detections)
        annotated_b64 = encode_image_base64(annotated)

    return {
        "model": "yoloe",
        "prompt_mode": "text",
        "detections": detections,
        "total_count": len(detections),
        "inference_time_ms": detections[0]["inference_ms"] if detections else 0,
        "image_annotated_base64": annotated_b64,
        "note": "YOLOE: deteksi + segmentasi mask (area % tersedia di mask_info)",
    }


@router.post("/detect-prompt-free")
async def detect_prompt_free(
    request: Request,
    file: UploadFile = File(...),
    confidence: float = Form(0.35),
    annotate: bool = Form(True),
):
    """
    Deteksi TANPA PROMPT — YOLOE mendeteksi semua objek yang relevan sendiri.
    
    INI FITUR UNIK YOLOE! Tidak ada model lain yang bisa ini.
    Berguna untuk mode 'scan sekitar' di Guidio: 
    pengguna tidak perlu tahu harus minta cari apa.
    """
    svc = get_service(request)

    img_bytes = await file.read()
    frame = bytes_to_numpy(img_bytes)

    detections = svc.detect_prompt_free(frame, confidence)

    annotated_b64 = None
    if annotate and detections:
        annotated = draw_detections(frame, detections)
        annotated_b64 = encode_image_base64(annotated)

    return {
        "model": "yoloe",
        "prompt_mode": "prompt-free",
        "detections": detections,
        "total_count": len(detections),
        "image_annotated_base64": annotated_b64,
        "note": "Prompt-free: YOLOE deteksi sendiri tanpa prompt apapun",
    }


@router.post("/detect-visual-prompt")
async def detect_visual_prompt(
    request: Request,
    frame_file: UploadFile = File(..., description="Frame target"),
    ref_file: UploadFile = File(..., description="Gambar referensi objek"),
    confidence: float = Form(0.25),
):
    """
    Deteksi dengan VISUAL PROMPT via SAVPE module YOLOE.
    Upload gambar referensi → model cari objek serupa di frame target.
    
    Use case: foto contoh lubang jalan → deteksi lubang serupa.
    """
    svc = get_service(request)

    frame_bytes = await frame_file.read()
    ref_bytes = await ref_file.read()

    frame = bytes_to_numpy(frame_bytes)
    ref = bytes_to_numpy(ref_bytes)

    detections = svc.detect_with_visual_prompt(frame, [ref], confidence)

    return {
        "model": "yoloe",
        "prompt_mode": "visual",
        "detections": detections,
        "total_count": len(detections),
        "note": "YOLOE SAVPE: deteksi berdasarkan gambar referensi visual",
    }