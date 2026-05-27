# backend/routers/grounded_sam.py
from fastapi import APIRouter, File, UploadFile, Form, HTTPException, Request
from typing import Optional

from utils.image_utils import bytes_to_numpy, encode_image_base64, draw_detections

router = APIRouter(prefix="/api/grounded-sam", tags=["Grounded-SAM"])


def get_service(request: Request):
    svc = request.app.state.services.get("grounded_sam")
    if svc is None or not svc.loaded:
        raise HTTPException(503, "Grounded-SAM belum di-load atau gagal load.")
    return svc


@router.get("/info")
async def get_info(request: Request):
    svc = request.app.state.services.get("grounded_sam")
    loaded = svc is not None and svc.loaded
    features = svc.get_features() if loaded else {}
    return {"loaded": loaded, **features}


@router.post("/analyze")
async def analyze_hazards(
    request: Request,
    file: UploadFile = File(...),
    prompt: Optional[str] = Form(None),
    include_hazard_map: bool = Form(True),
):
    """
    Analisis mendalam dengan SEGMENTASI PIXEL-PERFECT.
    
    Pipeline:
    1. Grounding DINO deteksi objek → bounding boxes
    2. SAM buat mask piksel per piksel untuk setiap box
    3. Analisis area hazard + tentukan jalur aman
    4. Return hazard map visual
    
    TIDAK real-time — gunakan untuk mode 'Scan Area' di Guidio.
    Hasilnya: deskripsi + hazard_map (gambar peta bahaya) + safe path.
    """
    svc = get_service(request)
    llm_svc = request.app.state.services.get("llm")

    img_bytes = await file.read()
    frame = bytes_to_numpy(img_bytes)

    result = svc.analyze_hazards(frame, prompt, include_hazard_map)

    # Enhance narasi dengan Claude
    if llm_svc and llm_svc.loaded and result["detections"]:
        result["narration"] = llm_svc.generate_scene_narration(result["detections"])

    return {
        "model": "grounded-sam",
        **result,
    }


@router.post("/safe-path")
async def get_safe_path(
    request: Request,
    file: UploadFile = File(...),
):
    """
    Khusus analisis jalur aman — output disederhanakan untuk TTS.
    Return: arah jalur aman + warning jika semua jalur terhalang.
    """
    svc = get_service(request)

    img_bytes = await file.read()
    frame = bytes_to_numpy(img_bytes)

    result = svc.analyze_hazards(frame, include_hazard_map=False)

    safe = result["safe_path_available"]
    direction = result.get("safe_path_direction", "depan")
    caution = result.get("safe_path_caution", False)

    if safe:
        if caution:
            tts = f"Jalur {direction} relatif aman tapi ada hambatan, hati-hati"
        else:
            tts = f"Jalur {direction} terlihat aman untuk dilalui"
    else:
        tts = "Hati-hati! Semua jalur di depan ada hambatan"

    return {
        "safe_path_available": safe,
        "direction": direction,
        "caution": caution,
        "tts_message": tts,
        "inference_ms": result["inference_ms"],
    }