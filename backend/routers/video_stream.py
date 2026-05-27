# backend/routers/video_stream.py
"""
WebSocket endpoint untuk streaming frame dari webcam atau file video.
Client (React) mengirim frame JPEG → server deteksi → kirim JSON hasil.

Endpoint:
  WS /ws/stream          — client kirim frame, server balas deteksi
  GET /api/stream/info   — info sumber video yang tersedia
  POST /api/stream/frame — satu frame via HTTP (alternatif WebSocket)
"""

import asyncio
import json
import time
import os
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Request, File, UploadFile, Form
from typing import Optional
from loguru import logger

from utils.image_utils import bytes_to_numpy, encode_image_base64, draw_detections
from utils.video_utils import VideoReader
from utils.camera_utils import CameraHealthChecker

router = APIRouter(tags=["Stream"])

# Cooldown: jangan ulang deteksi objek yang sama dalam N detik
_COOLDOWN_SEC = 3.0
_MAX_QUEUE = 2
_MAX_DIST_METER = 4.0


# ── WebSocket: terima frame dari React ────────────────────────────────────────

@router.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    """
    WebSocket endpoint utama.

    Protocol:
      Client → kirim JSON config dulu:
        {"model": "yolo-world", "prompt": null, "confidence": 0.30}
      Lalu kirim raw JPEG bytes setiap frame.

      Server → balas JSON setiap frame:
        {
          "messages": [{"text": "...", "priority": "critical|warning|info"}],
          "detections": [...],
          "inference_ms": 35.2,
          "model": "yolo-world",
          "frame_ok": true
        }
    """
    await websocket.accept()
    logger.info(f"WebSocket connected: {websocket.client}")

    app = websocket.app
    services = getattr(app.state, "services", {})

    # State default
    active_model = "yolo_world"
    prompt = None
    confidence = 0.30
    last_spoken: dict = {}  # {label: timestamp}
    health_checker = CameraHealthChecker()

    try:
        # Langkah 1: terima konfigurasi awal dari client
        try:
            raw_config = await asyncio.wait_for(websocket.receive_text(), timeout=5.0)
            config = json.loads(raw_config)
            active_model = config.get("model", "yolo_world").replace("-", "_")
            prompt = config.get("prompt")
            confidence = float(config.get("confidence", 0.30))
            logger.info(f"WS config: model={active_model}, conf={confidence}")
            await websocket.send_text(json.dumps({"type": "config_ok", "model": active_model}))
        except asyncio.TimeoutError:
            logger.warning("Tidak ada config dari client, pakai default yolo_world")
        except Exception as e:
            logger.warning(f"Config parse error: {e}")

        # Langkah 2: loop frame
        while True:
            try:
                frame_bytes = await asyncio.wait_for(
                    websocket.receive_bytes(), timeout=10.0
                )
            except asyncio.TimeoutError:
                await websocket.send_text(json.dumps({"type": "ping"}))
                continue

            # Bisa terima JSON update config di sela frame
            if frame_bytes[:1] == b"{":
                try:
                    cfg = json.loads(frame_bytes.decode())
                    if "model" in cfg:
                        active_model = cfg["model"].replace("-", "_")
                    if "prompt" in cfg:
                        prompt = cfg["prompt"]
                    if "confidence" in cfg:
                        confidence = float(cfg["confidence"])
                    await websocket.send_text(json.dumps({"type": "config_updated"}))
                    continue
                except Exception:
                    pass  # bukan JSON, anggap sebagai frame

            # Decode frame
            try:
                frame = bytes_to_numpy(frame_bytes)
            except Exception:
                await websocket.send_text(
                    json.dumps({"type": "error", "message": "Frame tidak valid"})
                )
                continue

            # Camera health check
            health = health_checker.check(frame)
            if not health["healthy"]:
                await websocket.send_text(json.dumps({
                    "type": "camera_warning",
                    "issues": health["issues"],
                    "messages": [{"text": health["issues"][0], "priority": "warning"}],
                }))
                continue

            # Deteksi dengan model yang dipilih
            svc = services.get(active_model)
            if svc is None or not svc.loaded:
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": f"Model '{active_model}' tidak di-load",
                }))
                continue

            try:
                t0 = time.time()
                detections = _run_detection(svc, active_model, frame, prompt, confidence)
                inf_ms = (time.time() - t0) * 1000
            except Exception as e:
                logger.error(f"Deteksi error: {e}")
                await websocket.send_text(json.dumps({
                    "type": "error", "message": str(e)
                }))
                continue

            # Filter pesan audio (cooldown + jarak + antrian)
            now = time.time()
            messages = []
            for det in detections:
                if det.get("distance_meter", 999) > _MAX_DIST_METER:
                    continue
                label = det.get("label_id", "objek")
                last_t = last_spoken.get(label, 0)
                if now - last_t < _COOLDOWN_SEC:
                    continue
                messages.append({
                    "text": det.get("tts_message", f"Ada {label}"),
                    "priority": det.get("danger_level", "info"),
                    "detection": det,
                })
                last_spoken[label] = now
                if len(messages) >= _MAX_QUEUE:
                    break

            # Kirim ke client
            await websocket.send_text(json.dumps({
                "type": "detections",
                "messages": messages,
                "detections": detections[:10],
                "inference_ms": round(inf_ms, 1),
                "model": active_model,
                "frame_ok": True,
            }, ensure_ascii=False))

    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected: {websocket.client}")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        try:
            await websocket.close()
        except Exception:
            pass


# ── WebSocket: server kirim frame dari video file ─────────────────────────────

@router.websocket("/ws/video-playback")
async def websocket_video_playback(websocket: WebSocket):
    """
    Server membaca video.mp4 dan mengirim frame + hasil deteksi ke client.
    Client hanya subscribe, tidak perlu kirim frame.

    Query params: ?model=yolo_world&fps=5&prompt=...
    """
    await websocket.accept()
    logger.info("Video playback WebSocket connected")

    app = websocket.app
    services = getattr(app.state, "services", {})
    video_path = getattr(app.state, "video_path", "vid/video.mp4")

    # Parse query params
    params = dict(websocket.query_params)
    model_key = params.get("model", "yolo_world").replace("-", "_")
    fps = min(int(params.get("fps", "5")), 15)
    prompt = params.get("prompt")
    confidence = float(params.get("confidence", "0.30"))
    frame_interval = 1.0 / fps

    if not os.path.exists(video_path):
        await websocket.send_text(json.dumps({
            "type": "error",
            "message": f"Video tidak ditemukan: {video_path}",
        }))
        await websocket.close()
        return

    svc = services.get(model_key)
    if svc is None or not svc.loaded:
        await websocket.send_text(json.dumps({
            "type": "error",
            "message": f"Model '{model_key}' tidak di-load",
        }))
        await websocket.close()
        return

    reader = VideoReader(video_path)
    await websocket.send_text(json.dumps({
        "type": "video_info",
        "total_frames": reader.total_frames,
        "fps_original": reader.fps,
        "fps_processing": fps,
        "model": model_key,
    }))

    frame_idx = 0
    try:
        for frame in reader.iter_frames(step=max(1, int(reader.fps / fps))):
            t0 = time.time()

            try:
                detections = _run_detection(svc, model_key, frame, prompt, confidence)
            except Exception as e:
                detections = []
                logger.warning(f"Frame {frame_idx} deteksi error: {e}")

            # Encode frame + annotasi
            annotated = draw_detections(frame, detections) if detections else frame
            frame_b64 = encode_image_base64(annotated, quality=70)

            payload = json.dumps({
                "type": "frame",
                "frame_index": frame_idx,
                "frame_base64": frame_b64,
                "detections": detections[:8],
                "inference_ms": round((time.time() - t0) * 1000, 1),
                "model": model_key,
            }, ensure_ascii=False)

            try:
                await websocket.send_text(payload)
            except WebSocketDisconnect:
                break

            frame_idx += 1

            # Throttle ke target FPS
            elapsed = time.time() - t0
            sleep_t = max(0.0, frame_interval - elapsed)
            if sleep_t > 0:
                await asyncio.sleep(sleep_t)

        await websocket.send_text(json.dumps({"type": "video_end", "total_frames": frame_idx}))

    except WebSocketDisconnect:
        logger.info("Video playback client disconnected")
    except Exception as e:
        logger.error(f"Video playback error: {e}")
    finally:
        reader.release()


# ── REST: satu frame via HTTP (untuk testing tanpa WebSocket) ─────────────────

@router.post("/api/stream/frame")
async def process_single_frame(
    request: Request,
    file: UploadFile = File(...),
    model: str = Form("yolo_world"),
    prompt: Optional[str] = Form(None),
    confidence: float = Form(0.30),
    annotate: bool = Form(True),
):
    """
    Proses satu frame via HTTP POST.
    Alternatif dari WebSocket untuk testing atau penggunaan satu-kali.
    """
    services = request.app.state.services
    model_key = model.replace("-", "_")

    svc = services.get(model_key)
    if svc is None or not svc.loaded:
        from fastapi import HTTPException
        raise HTTPException(503, f"Model '{model_key}' tidak di-load")

    img_bytes = await file.read()
    frame = bytes_to_numpy(img_bytes)

    t0 = time.time()
    detections = _run_detection(svc, model_key, frame, prompt, confidence)
    inf_ms = (time.time() - t0) * 1000

    annotated_b64 = None
    if annotate and detections:
        annotated = draw_detections(frame, detections)
        annotated_b64 = encode_image_base64(annotated)

    return {
        "model": model_key,
        "detections": detections[:10],
        "total_count": len(detections),
        "inference_ms": round(inf_ms, 1),
        "image_annotated_base64": annotated_b64,
    }


@router.get("/api/stream/info")
async def stream_info(request: Request):
    """Info tentang sumber video yang tersedia."""
    video_path = getattr(request.app.state, "video_path", "")
    video_exists = os.path.exists(video_path) if video_path else False

    video_meta = {}
    if video_exists:
        try:
            reader = VideoReader(video_path)
            video_meta = {
                "total_frames": reader.total_frames,
                "fps": reader.fps,
                "width": reader.width,
                "height": reader.height,
                "duration_sec": round(reader.total_frames / reader.fps, 1) if reader.fps > 0 else 0,
            }
            reader.release()
        except Exception as e:
            video_meta = {"error": str(e)}

    return {
        "webcam_available": True,  # asumsikan webcam tersedia
        "video_file": {
            "path": video_path,
            "exists": video_exists,
            **video_meta,
        },
        "websocket_endpoints": {
            "stream_from_client": "ws://localhost:8000/ws/stream",
            "video_playback": "ws://localhost:8000/ws/video-playback?model=yolo_world&fps=5",
        },
    }


# ── Internal helper ────────────────────────────────────────────────────────────

def _run_detection(svc, model_key: str, frame, prompt, confidence: float) -> list:
    """
    Dispatch deteksi ke service yang tepat berdasarkan model_key.
    Return list deteksi standar.
    """
    if model_key == "yolo_world":
        custom = [p.strip() for p in prompt.split(",") if p.strip()] if prompt else None
        return svc.detect(frame, custom_prompt=custom, confidence=confidence)

    elif model_key == "yoloe":
        custom = [p.strip() for p in prompt.split(",") if p.strip()] if prompt else None
        return svc.detect_with_text_prompt(frame, custom, confidence)

    elif model_key == "grounding_dino":
        result = svc.detect(frame, prompt)
        return result.get("detections", [])

    elif model_key == "grounded_sam":
        result = svc.analyze_hazards(frame, prompt, include_hazard_map=False)
        return result.get("detections", [])

    else:
        raise ValueError(f"Model '{model_key}' tidak dikenali")