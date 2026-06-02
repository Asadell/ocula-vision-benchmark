# backend/routers/yoloe.py
"""
Router YOLOE untuk Guidio Vision Benchmark.

Endpoint:
  GET  /api/yoloe/info
  POST /api/yoloe/detect              → text prompt + segmentation
  POST /api/yoloe/detect-prompt-free  → prompt-free mode
  POST /api/yoloe/detect-visual-prompt→ visual prompt via SAVPE (bbox)
  POST /api/yoloe/describe-scene      → narasi Claude Haiku
  POST /api/yoloe/calibrate           → kalibrasi focal length
"""
import json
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
    focal_length: Optional[float] = Form(None),
):
    """
    Deteksi + SEGMENTASI dengan YOLOE menggunakan text prompt.

    - prompt: nama kelas dipisah koma, misal "person,hole,motorcycle"
              Kosongkan untuk vocabulary default Guidio.
    - focal_length: override estimasi jarak (pixel). Default=615.
                    Dapatkan nilai ini dari endpoint /api/yoloe/calibrate.

    Response menyertakan mask_info.area_percentage untuk tiap deteksi —
    berguna mengetahui seberapa besar lubang/rintangan.
    """
    svc = get_service(request)

    img_bytes = await file.read()
    frame = bytes_to_numpy(img_bytes)

    custom_prompt = None
    if prompt and prompt.strip():
        custom_prompt = [p.strip() for p in prompt.split(",") if p.strip()]

    detections = svc.detect_with_text_prompt(
        frame, custom_prompt, confidence, focal_length=focal_length
    )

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
    confidence: float = Form(0.25),
    annotate: bool = Form(True),
    focal_length: Optional[float] = Form(None),
):
    """
    Deteksi TANPA PROMPT — YOLOE mendeteksi semua objek yang relevan sendiri.

    Fitur unik YOLOE yang tidak ada di model lain.
    Berguna untuk mode 'scan sekitar' di Guidio.

    Catatan: Untuk hasil optimal membutuhkan model yoloe-v8{size}-seg-pf.pt.
    Jika tidak tersedia, akan menggunakan simplified mode dengan vocabulary default.
    Cek field 'pf_mode' di response untuk mengetahui mode yang dipakai.
    """
    svc = get_service(request)

    img_bytes = await file.read()
    frame = bytes_to_numpy(img_bytes)

    detections = svc.detect_prompt_free(frame, confidence, focal_length=focal_length)
    pf_mode = "proper" if svc._pf_available else "simplified"

    annotated_b64 = None
    if annotate and detections:
        annotated = draw_detections(frame, detections)
        annotated_b64 = encode_image_base64(annotated)

    return {
        "model": "yoloe",
        "prompt_mode": "prompt-free",
        "pf_mode": pf_mode,
        "pf_note": (
            "Menggunakan model -pf.pt khusus (optimal)"
            if pf_mode == "proper"
            else (
                "Simplified mode — download yoloe-v8l-seg-pf.pt untuk hasil lebih akurat: "
                "huggingface-cli download jameslahm/yoloe yoloe-v8l-seg-pf.pt"
            )
        ),
        "detections": detections,
        "total_count": len(detections),
        "image_annotated_base64": annotated_b64,
    }


@router.post("/detect-visual-prompt")
async def detect_visual_prompt(
    request: Request,
    frame_file: UploadFile = File(..., description="Gambar sumber yang berisi objek referensi"),
    bboxes: str = Form(..., description='JSON array bbox [[x1,y1,x2,y2], ...] di dalam frame_file'),
    ref_file: Optional[UploadFile] = File(None, description="Target image (opsional, untuk cross-image mode)"),
    confidence: float = Form(0.25),
    focal_length: Optional[float] = Form(None),
):
    """
    Deteksi dengan VISUAL PROMPT via SAVPE module YOLOE.

    Berdasarkan source code resmi (predict_visual_prompt.py & app.py):
    - User menentukan bounding box (bboxes) di dalam frame sebagai referensi visual
    - YOLOE mencari objek serupa berdasarkan visual embedding

    Mode Intra-Image (ref_file tidak diupload):
      YOLOE mendeteksi objek serupa DALAM gambar yang sama.

    Mode Cross-Image (ref_file diupload):
      frame_file = gambar sumber dengan bbox referensi
      ref_file   = target gambar untuk dicari objek serupanya

    Format bboxes: JSON array, contoh:
      [[100, 200, 300, 400]]           → 1 bbox
      [[100, 200, 300, 400], [50, 60, 150, 200]]  → 2 bbox
    """
    svc = get_service(request)

    # Parse bboxes dari JSON string
    try:
        bboxes_list = json.loads(bboxes)
        if not isinstance(bboxes_list, list) or len(bboxes_list) == 0:
            raise ValueError("bboxes harus array tidak kosong")
        # Validasi tiap bbox punya 4 nilai
        for i, bb in enumerate(bboxes_list):
            if len(bb) != 4:
                raise ValueError(f"bbox[{i}] harus punya 4 nilai [x1,y1,x2,y2]")
    except (json.JSONDecodeError, ValueError) as e:
        raise HTTPException(422, f"Format bboxes tidak valid: {e}. Contoh: [[100,200,300,400]]")

    frame_bytes = await frame_file.read()
    frame = bytes_to_numpy(frame_bytes)

    ref_frame = None
    if ref_file is not None:
        ref_bytes = await ref_file.read()
        ref_frame = bytes_to_numpy(ref_bytes)

    result = svc.detect_with_visual_prompt(
        frame=frame,
        bboxes=bboxes_list,
        ref_frame=ref_frame,
        confidence=confidence,
        focal_length=focal_length,
    )

    # Annotate target image (ref_frame jika cross-image, frame jika intra)
    target_frame = ref_frame if ref_frame is not None else frame
    annotated_b64 = None
    if result["detections"]:
        annotated = draw_detections(target_frame, result["detections"])
        annotated_b64 = encode_image_base64(annotated)

    return {
        "model": "yoloe",
        "prompt_mode": "visual",
        "visual_mode": result["mode"],
        "detections": result["detections"],
        "total_count": result["total_count"],
        "inference_ms": result["inference_ms"],
        "image_annotated_base64": annotated_b64,
        "note": (
            f"YOLOE SAVPE: {'cross-image' if ref_frame is not None else 'intra-image'} "
            f"visual prompt dengan {len(bboxes_list)} bbox referensi"
        ),
    }


@router.post("/calibrate")
async def calibrate_focal_length(
    file: UploadFile = File(..., description="Foto objek referensi"),
    known_object_cm: float = Form(..., description="Tinggi nyata objek dalam cm"),
    known_distance_cm: float = Form(..., description="Jarak ke objek dalam cm"),
    bbox_height_px: int = Form(..., description="Tinggi bbox objek dalam pixel"),
):
    """
    Kalibrasi focal length untuk estimasi jarak yang lebih akurat.

    Cara pakai:
    1. Foto objek dengan jarak yang DIKETAHUI (misal: 100cm)
    2. Ukur tinggi bounding box objek di gambar (dalam pixel)
    3. Masukkan tinggi nyata objek (misal: orang = 170cm)
    4. Simpan nilai focal_length_px dan gunakan di endpoint /detect

    Formula: focal_length = (bbox_height_px * known_distance_cm) / known_object_cm
    """
    if bbox_height_px <= 0:
        raise HTTPException(422, "bbox_height_px harus > 0")
    if known_object_cm <= 0 or known_distance_cm <= 0:
        raise HTTPException(422, "known_object_cm dan known_distance_cm harus > 0")

    focal = (bbox_height_px * known_distance_cm) / known_object_cm

    return {
        "focal_length_px": round(focal, 1),
        "calibration_note": (
            f"Kamera dikalibrasi: objek {known_object_cm}cm "
            f"dari jarak {known_distance_cm}cm = bbox {bbox_height_px}px"
        ),
        "usage": (
            "Gunakan nilai focal_length_px ini di parameter focal_length "
            "pada endpoint /detect dan /detect-prompt-free"
        ),
    }


@router.post("/describe-scene")
async def describe_scene(
    request: Request,
    file: UploadFile = File(...),
    prompt: Optional[str] = Form(None),
    confidence: float = Form(0.30),
    use_vision: bool = Form(False),
):
    """
    Narasi scene YOLOE + Claude Haiku (Anthropic).

    YOLOE mendeteksi objek (dengan segmentation mask) →
    Claude Haiku generate narasi bahasa Indonesia yang natural untuk tunanetra.

    Lebih baik dari YOLO-World describe-scene karena YOLOE juga memberikan
    info ukuran objek via mask (misal: "lubang besar 2m di depan").

    use_vision=True: kirim gambar langsung ke Claude untuk analisis visual
    use_vision=False: kirim teks deteksi saja (lebih cepat, default)
    """
    svc = get_service(request)
    anthropic_svc = getattr(request.app.state, "anthropic", None)

    img_bytes = await file.read()
    frame = bytes_to_numpy(img_bytes)

    custom_prompt = [p.strip() for p in prompt.split(",") if p.strip()] if prompt else None
    detections = svc.detect_with_text_prompt(frame, custom_prompt, confidence)

    # Generate narasi via Claude Haiku
    if anthropic_svc and anthropic_svc.available:
        if use_vision:
            img_b64 = encode_image_base64(frame)
            narration = anthropic_svc.describe_scene_with_image(
                image_base64=img_b64,
                detections=detections,
                model_name="YOLOE",
            )
        else:
            narration = anthropic_svc.describe_scene(
                detections=detections,
                model_name="YOLOE",
            )
        narration_source = "claude-haiku-4-5"
    else:
        from services.anthropic_service import _simple_narration
        narration = _simple_narration(detections)
        narration_source = "simple_fallback"

    annotated_b64 = None
    if detections:
        annotated = draw_detections(frame, detections)
        annotated_b64 = encode_image_base64(annotated)

    return {
        "model": "yoloe",
        "narration_source": narration_source,
        "detections": detections[:8],
        "total_count": len(detections),
        "scene_narration": narration,
        "image_annotated_base64": annotated_b64,
    }