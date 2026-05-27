# backend/routers/compare.py
"""
Router /api/compare — jalankan semua model sekaligus pada gambar yang sama,
lalu bandingkan hasilnya side-by-side.
"""

import asyncio
import time
from fastapi import APIRouter, File, UploadFile, Form, Request, HTTPException
from typing import Optional

from utils.image_utils import bytes_to_numpy, encode_image_base64, draw_detections

router = APIRouter(prefix="/api/compare", tags=["Compare"])


# ── Helper: jalankan satu model dengan graceful fallback ──────────────────────

def _run_yolo_world(svc, frame, prompt, confidence):
    """Jalankan YOLO-World dan return dict hasil standar."""
    t0 = time.time()
    custom = [p.strip() for p in prompt.split(",") if p.strip()] if prompt else None
    try:
        dets = svc.detect(frame, custom_prompt=custom, confidence=confidence)
    except Exception as e:
        return {"error": str(e), "detections": [], "inference_ms": 0}

    ms = (time.time() - t0) * 1000
    annotated = draw_detections(frame, dets) if dets else frame
    return {
        "model": "yolo-world",
        "detections": dets,
        "total_count": len(dets),
        "inference_ms": round(ms, 1),
        "image_annotated_base64": encode_image_base64(annotated),
        "features_highlighted": [
            "✅ Real-time (~30-50 FPS di GPU)",
            "✅ Text prompt — custom vocabulary",
            "✅ Re-parameterisasi → zero overhead saat deploy",
            "✅ TFLite export untuk Android",
            "❌ Tidak ada segmentasi",
            "❌ Tidak paham kalimat kompleks",
        ],
    }


def _run_yoloe(svc, frame, prompt, confidence):
    """Jalankan YOLOE dan return dict hasil standar."""
    t0 = time.time()
    custom = [p.strip() for p in prompt.split(",") if p.strip()] if prompt else None
    try:
        dets = svc.detect_with_text_prompt(frame, custom, confidence)
    except Exception as e:
        return {"error": str(e), "detections": [], "inference_ms": 0}

    ms = (time.time() - t0) * 1000
    annotated = draw_detections(frame, dets) if dets else frame
    has_mask = any(d.get("mask_info") for d in dets)
    return {
        "model": "yoloe",
        "detections": dets,
        "total_count": len(dets),
        "inference_ms": round(ms, 1),
        "image_annotated_base64": encode_image_base64(annotated),
        "has_segmentation": has_mask,
        "features_highlighted": [
            "✅ Real-time (~25-40 FPS di GPU)",
            "✅ Segmentasi mask — tahu ukuran persis objek",
            "✅ Prompt-free — deteksi sendiri tanpa prompt",
            "✅ Visual prompt (SAVPE module)",
            "✅ TFLite export untuk Android",
            "❌ Tidak paham kalimat kompleks",
        ],
    }


def _run_grounding_dino(svc, frame, prompt, confidence):
    """Jalankan Grounding DINO dan return dict hasil standar."""
    t0 = time.time()
    try:
        result = svc.detect(frame, prompt)
        dets = result["detections"]
    except Exception as e:
        return {"error": str(e), "detections": [], "inference_ms": 0}

    ms = (time.time() - t0) * 1000
    annotated = draw_detections(frame, dets) if dets else frame
    return {
        "model": "grounding-dino",
        "detections": dets,
        "total_count": len(dets),
        "inference_ms": round(ms, 1),
        "image_annotated_base64": encode_image_base64(annotated),
        "features_highlighted": [
            "✅ Akurasi tertinggi (COCO zero-shot 52.5 AP)",
            "✅ Paham kalimat kompleks",
            "✅ Bidirectional cross-attention teks ↔ gambar",
            "✅ Zero-shot terbaik",
            "❌ Lambat untuk real-time (100-200ms)",
            "❌ Tidak ada segmentasi",
        ],
    }


def _run_grounded_sam(svc, frame, prompt, confidence):
    """Jalankan Grounded-SAM dan return dict hasil standar."""
    t0 = time.time()
    try:
        result = svc.analyze_hazards(frame, prompt, include_hazard_map=True)
        dets = result["detections"]
    except Exception as e:
        return {"error": str(e), "detections": [], "inference_ms": 0}

    ms = (time.time() - t0) * 1000
    annotated = draw_detections(frame, dets) if dets else frame
    return {
        "model": "grounded-sam",
        "detections": dets,
        "total_count": len(dets),
        "inference_ms": round(ms, 1),
        "image_annotated_base64": encode_image_base64(annotated),
        "hazard_map_base64": result.get("hazard_map_base64"),
        "safe_path_available": result.get("safe_path_available"),
        "safe_path_direction": result.get("safe_path_direction"),
        "narration": result.get("narration"),
        "features_highlighted": [
            "✅ Segmentasi pixel-perfect (SAM)",
            "✅ Hazard map visual",
            "✅ Analisis jalur aman otomatis",
            "✅ Paham kalimat kompleks (via Grounding DINO)",
            "❌ Paling lambat (200-500ms)",
            "❌ Butuh VRAM besar",
        ],
    }


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/all")
async def compare_all(
    request: Request,
    file: UploadFile = File(...),
    prompt: Optional[str] = Form(None),
    confidence: float = Form(0.30),
    skip_slow: bool = Form(False),
):
    """
    Jalankan semua model pada gambar yang sama dan bandingkan hasilnya.

    Parameter:
    - file: gambar upload
    - prompt: kategori yang dicari (pisah koma, atau kalimat untuk DINO)
    - confidence: threshold deteksi
    - skip_slow: jika True, skip Grounding DINO & Grounded-SAM (untuk demo cepat)

    Response berisi hasil tiap model + ringkasan perbandingan.
    """
    services = request.app.state.services
    img_bytes = await file.read()
    frame = bytes_to_numpy(img_bytes)

    results: dict = {}
    errors: dict = {}

    # ── YOLO-World ─────────────────────────────────────────────────────────
    yw_svc = services.get("yolo_world")
    if yw_svc and yw_svc.loaded:
        try:
            results["yolo_world"] = await asyncio.get_event_loop().run_in_executor(
                None, _run_yolo_world, yw_svc, frame, prompt, confidence
            )
        except Exception as e:
            errors["yolo_world"] = str(e)
    else:
        errors["yolo_world"] = "Model tidak di-load"

    # ── YOLOE ──────────────────────────────────────────────────────────────
    ye_svc = services.get("yoloe")
    if ye_svc and ye_svc.loaded:
        try:
            results["yoloe"] = await asyncio.get_event_loop().run_in_executor(
                None, _run_yoloe, ye_svc, frame, prompt, confidence
            )
        except Exception as e:
            errors["yoloe"] = str(e)
    else:
        errors["yoloe"] = "Model tidak di-load"

    if not skip_slow:
        # ── Grounding DINO ─────────────────────────────────────────────────
        gd_svc = services.get("grounding_dino")
        if gd_svc and gd_svc.loaded:
            try:
                results["grounding_dino"] = await asyncio.get_event_loop().run_in_executor(
                    None, _run_grounding_dino, gd_svc, frame, prompt, confidence
                )
            except Exception as e:
                errors["grounding_dino"] = str(e)
        else:
            errors["grounding_dino"] = "Model tidak di-load"

        # ── Grounded-SAM ───────────────────────────────────────────────────
        gs_svc = services.get("grounded_sam")
        if gs_svc and gs_svc.loaded:
            try:
                results["grounded_sam"] = await asyncio.get_event_loop().run_in_executor(
                    None, _run_grounded_sam, gs_svc, frame, prompt, confidence
                )
            except Exception as e:
                errors["grounded_sam"] = str(e)
        else:
            errors["grounded_sam"] = "Model tidak di-load"

    # ── Summary statistik ──────────────────────────────────────────────────
    summary = _build_summary(results)

    # ── LLM summary (opsional) ─────────────────────────────────────────────
    llm_summary = None
    llm_svc = services.get("llm")
    if llm_svc and llm_svc.loaded and results:
        model_results_for_llm = {
            k: {"detections": v.get("detections", []), "inference_ms": v.get("inference_ms", 0)}
            for k, v in results.items()
        }
        try:
            llm_summary = await asyncio.get_event_loop().run_in_executor(
                None, llm_svc.compare_models_summary, model_results_for_llm
            )
        except Exception as e:
            llm_summary = f"LLM summary tidak tersedia: {e}"

    return {
        "results": results,
        "errors": errors,
        "summary": summary,
        "llm_summary": llm_summary,
        "prompt_used": prompt,
        "confidence_used": confidence,
    }


@router.post("/yolo-only")
async def compare_yolo_only(
    request: Request,
    file: UploadFile = File(...),
    prompt: Optional[str] = Form(None),
    confidence: float = Form(0.30),
):
    """
    Bandingkan hanya YOLO-World vs YOLOE — keduanya real-time.
    Cocok untuk demo cepat tanpa menunggu Grounding DINO/SAM.
    """
    services = request.app.state.services
    img_bytes = await file.read()
    frame = bytes_to_numpy(img_bytes)

    results = {}
    errors = {}

    yw_svc = services.get("yolo_world")
    if yw_svc and yw_svc.loaded:
        results["yolo_world"] = _run_yolo_world(yw_svc, frame, prompt, confidence)
    else:
        errors["yolo_world"] = "Tidak di-load"

    ye_svc = services.get("yoloe")
    if ye_svc and ye_svc.loaded:
        results["yoloe"] = _run_yoloe(ye_svc, frame, prompt, confidence)
    else:
        errors["yoloe"] = "Tidak di-load"

    return {
        "results": results,
        "errors": errors,
        "summary": _build_summary(results),
        "note": "Hanya YOLO-World vs YOLOE (model real-time)",
    }


@router.get("/features")
async def get_features_comparison():
    """
    Return tabel perbandingan fitur 4 model — untuk ditampilkan di frontend
    tanpa perlu upload gambar.
    """
    return {
        "models": {
            "yolo_world": {
                "name": "YOLO-World",
                "tagline": "Real-time open-vocabulary detector",
                "paper": "CVPR 2024",
                "speed_fps_gpu": "30-50",
                "speed_ms_gpu": "20-35",
                "coco_ap_zeroshot": "35-47",
                "features": {
                    "open_vocabulary": True,
                    "text_prompt": True,
                    "image_prompt": True,
                    "prompt_free": False,
                    "segmentation": False,
                    "complex_sentences": False,
                    "realtime": True,
                    "on_device_android": True,
                },
                "guidio_layer": "Layer 2 — Real-time Server",
                "recommended_for": "Peringatan obstacle real-time",
                "color": "#3B82F6",  # biru
            },
            "yoloe": {
                "name": "YOLOE",
                "tagline": "Real-time + segmentasi + prompt-free",
                "paper": "ICCV 2025",
                "speed_fps_gpu": "25-40",
                "speed_ms_gpu": "25-40",
                "coco_ap_zeroshot": "40-45",
                "features": {
                    "open_vocabulary": True,
                    "text_prompt": True,
                    "image_prompt": True,
                    "prompt_free": True,
                    "segmentation": True,
                    "complex_sentences": False,
                    "realtime": True,
                    "on_device_android": True,
                },
                "guidio_layer": "Layer 2+3 — Real-time + On-demand",
                "recommended_for": "Deteksi lubang jalan + area aman",
                "color": "#10B981",  # hijau
            },
            "grounding_dino": {
                "name": "Grounding DINO",
                "tagline": "Akurasi tertinggi, paham kalimat kompleks",
                "paper": "ECCV 2024",
                "speed_fps_gpu": "5-10",
                "speed_ms_gpu": "100-200",
                "coco_ap_zeroshot": "48-52",
                "features": {
                    "open_vocabulary": True,
                    "text_prompt": True,
                    "image_prompt": False,
                    "prompt_free": False,
                    "segmentation": False,
                    "complex_sentences": True,
                    "realtime": False,
                    "on_device_android": False,
                },
                "guidio_layer": "Layer 3 — On-demand Scene Description",
                "recommended_for": "'Ada apa di sekitarku?' — deskripsi detail",
                "color": "#F59E0B",  # kuning
            },
            "grounded_sam": {
                "name": "Grounded-SAM",
                "tagline": "Segmentasi pixel-perfect + hazard map",
                "paper": "arXiv 2024",
                "speed_fps_gpu": "2-5",
                "speed_ms_gpu": "200-500",
                "coco_ap_zeroshot": "~50",
                "features": {
                    "open_vocabulary": True,
                    "text_prompt": True,
                    "image_prompt": False,
                    "prompt_free": False,
                    "segmentation": True,
                    "complex_sentences": True,
                    "realtime": False,
                    "on_device_android": False,
                },
                "guidio_layer": "Layer 4 — Background Risk Zone Mapping",
                "recommended_for": "Peta area bahaya, analisis mendalam",
                "color": "#EF4444",  # merah
            },
        },
        "feature_labels": {
            "open_vocabulary": "Open Vocabulary",
            "text_prompt": "Text Prompt",
            "image_prompt": "Image Prompt",
            "prompt_free": "Prompt-Free Mode",
            "segmentation": "Segmentation Mask",
            "complex_sentences": "Kalimat Kompleks",
            "realtime": "Real-time (<50ms)",
            "on_device_android": "On-device Android",
        },
    }


# ── Internal helper ────────────────────────────────────────────────────────────

def _build_summary(results: dict) -> dict:
    """Hitung statistik perbandingan dari semua model."""
    if not results:
        return {}

    timing = {k: v.get("inference_ms", 999) for k, v in results.items()}
    counts = {k: v.get("total_count", 0) for k, v in results.items()}

    fastest = min(timing, key=timing.get) if timing else None
    most_dets = max(counts, key=counts.get) if counts else None

    return {
        "fastest_model": fastest,
        "fastest_ms": timing.get(fastest, 0),
        "most_detections_model": most_dets,
        "most_detections_count": counts.get(most_dets, 0),
        "timing_ms": timing,
        "detection_counts": counts,
        "speed_ranking": sorted(timing.keys(), key=lambda k: timing[k]),
        "detection_ranking": sorted(counts.keys(), key=lambda k: counts[k], reverse=True),
    }