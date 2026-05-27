# backend/routers/grounding_dino.py
from fastapi import APIRouter, File, UploadFile, Form, HTTPException, Request
from typing import Optional

from utils.image_utils import bytes_to_numpy, encode_image_base64, draw_detections

router = APIRouter(prefix="/api/grounding-dino", tags=["Grounding DINO"])


def get_service(request: Request):
    svc = request.app.state.services.get("grounding_dino")
    if svc is None or not svc.loaded:
        raise HTTPException(503, "Grounding DINO belum di-load atau gagal load.")
    return svc


@router.get("/info")
async def get_info(request: Request):
    svc = request.app.state.services.get("grounding_dino")
    loaded = svc is not None and svc.loaded
    features = svc.get_features() if loaded else {}
    return {"loaded": loaded, **features}


@router.post("/detect")
async def detect(
    request: Request,
    file: UploadFile = File(...),
    prompt: Optional[str] = Form(None),
    box_threshold: float = Form(0.35),
    text_threshold: float = Form(0.25),
    annotate: bool = Form(True),
):
    """
    Deteksi dengan Grounding DINO.
    
    Prompt bisa berupa kalimat kompleks!
    Contoh: "person . motorcycle . car" atau
            "hole or uneven surface on the road"
    
    KEUNGGULAN: memahami deskripsi kontekstual yang YOLO-World tidak bisa.
    TRADE-OFF: lebih lambat (100-200ms per frame).
    """
    svc = get_service(request)

    img_bytes = await file.read()
    frame = bytes_to_numpy(img_bytes)

    result = svc.detect(frame, prompt, box_threshold, text_threshold)

    annotated_b64 = None
    if annotate and result["detections"]:
        annotated = draw_detections(frame, result["detections"])
        annotated_b64 = encode_image_base64(annotated)

    return {
        "model": "grounding-dino",
        "detections": result["detections"],
        "total_count": result["total"],
        "inference_time_ms": result["inference_ms"],
        "prompt_used": result["prompt_used"],
        "image_annotated_base64": annotated_b64,
    }


@router.post("/describe-scene")
async def describe_scene(
    request: Request,
    file: UploadFile = File(...),
    custom_prompt: Optional[str] = Form(None),
):
    """
    Mode 'Describe Scene' — analisis mendalam dengan narasi.
    
    Digunakan saat pengguna bertanya: "Ada apa di sekitar saya?"
    Grounding DINO + Claude API → narasi lengkap bahasa Indonesia.
    
    Tidak real-time, tapi menghasilkan deskripsi paling akurat dan detail.
    """
    svc = get_service(request)
    llm_svc = request.app.state.services.get("llm")

    img_bytes = await file.read()
    frame = bytes_to_numpy(img_bytes)

    result = svc.describe_scene(frame, custom_prompt)
    detections = result["detections"]

    # Enhance narasi dengan Claude jika tersedia
    enhanced_narration = result["scene_narration"]
    if llm_svc and llm_svc.loaded and detections:
        enhanced_narration = llm_svc.generate_scene_narration(detections)

    return {
        "model": "grounding-dino",
        "detections": detections,
        "total_count": len(detections),
        "inference_time_ms": result["inference_ms"],
        "scene_narration": enhanced_narration,
        "scene_narration_basic": result["scene_narration"],
    }


@router.post("/complex-query")
async def complex_query(
    request: Request,
    file: UploadFile = File(...),
    query: str = Form(...),
):
    """
    Deteksi berdasarkan query deskriptif yang kompleks.
    
    Ini showcase KEUNGGULAN TERBESAR Grounding DINO vs YOLO-based models.
    
    Contoh query:
    - "lubang atau permukaan tidak rata di jalan"
    - "orang yang membawa barang besar"
    - "area yang aman untuk berjalan"
    - "kendaraan yang sedang bergerak"
    """
    svc = get_service(request)

    img_bytes = await file.read()
    frame = bytes_to_numpy(img_bytes)

    result = svc.detect_complex_query(frame, query)

    annotated_b64 = None
    if result["detections"]:
        annotated = draw_detections(frame, result["detections"])
        annotated_b64 = encode_image_base64(annotated)

    return {
        "model": "grounding-dino",
        "query": query,
        "query_type": "complex",
        "detections": result["detections"],
        "total_count": len(result["detections"]),
        "inference_time_ms": result["inference_ms"],
        "image_annotated_base64": annotated_b64,
        "note": f"Grounding DINO bisa memahami query kompleks: '{query}'",
    }