# backend/utils/image_utils.py
import base64
import io
import time
import numpy as np
import cv2
from PIL import Image
from typing import Tuple, Optional
import supervision as sv


def decode_base64_image(b64_string: str) -> np.ndarray:
    """Decode base64 string menjadi numpy array BGR (OpenCV format)."""
    if "," in b64_string:
        b64_string = b64_string.split(",")[1]
    img_bytes = base64.b64decode(b64_string)
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Gagal decode gambar dari base64")
    return img


def encode_image_base64(img: np.ndarray, quality: int = 85) -> str:
    """Encode numpy array BGR menjadi base64 JPEG string."""
    _, buffer = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buffer).decode("utf-8")


def bytes_to_numpy(img_bytes: bytes) -> np.ndarray:
    """Convert raw bytes (dari file upload) menjadi numpy array BGR."""
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Gagal decode gambar")
    return img


def resize_for_inference(img: np.ndarray, target_size: int = 640) -> np.ndarray:
    """Resize gambar untuk inference tanpa mengubah aspect ratio."""
    h, w = img.shape[:2]
    if max(h, w) <= target_size:
        return img
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(img, (new_w, new_h))


def draw_detections(
    img: np.ndarray,
    detections: list,
    show_distance: bool = True,
    show_danger: bool = True,
) -> np.ndarray:
    """
    Gambar bounding box dan label di atas gambar.
    
    Warna berdasarkan danger level:
    - critical: merah
    - warning: kuning/oranye
    - info: hijau
    """
    result = img.copy()
    
    color_map = {
        "critical": (0, 0, 255),    # merah (BGR)
        "warning": (0, 165, 255),   # oranye
        "info": (0, 200, 0),        # hijau
    }
    
    for det in detections:
        bbox = det.get("bbox", {})
        x1 = bbox.get("x1", 0)
        y1 = bbox.get("y1", 0)
        x2 = bbox.get("x2", 0)
        y2 = bbox.get("y2", 0)
        
        danger = det.get("danger_level", "info")
        color = color_map.get(danger, (0, 200, 0))
        
        # Gambar bounding box
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
        
        # Buat label
        label = det.get("label_id", det.get("label_en", "?"))
        parts = [label]
        
        if show_distance:
            dist = det.get("distance_meter", 0)
            parts.append(f"{dist:.1f}m")
        
        conf = det.get("confidence", 0)
        parts.append(f"{conf:.0%}")
        
        label_text = " | ".join(parts)
        
        # Background untuk teks
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(result, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        
        # Teks label
        cv2.putText(
            result, label_text,
            (x1 + 2, y1 - 3),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            (255, 255, 255), 1, cv2.LINE_AA
        )
    
    return result


def draw_masks(img: np.ndarray, masks_data: list) -> np.ndarray:
    """Overlay segmentation masks dengan warna transparan."""
    result = img.copy()
    overlay = img.copy()
    
    colors = [
        (255, 100, 100), (100, 255, 100), (100, 100, 255),
        (255, 255, 100), (255, 100, 255), (100, 255, 255),
    ]
    
    for i, mask_info in enumerate(masks_data):
        raw_mask = mask_info.get("raw_mask")
        if raw_mask is None:
            continue
        
        color = colors[i % len(colors)]
        mask_bool = raw_mask.astype(bool)
        overlay[mask_bool] = color
    
    cv2.addWeighted(overlay, 0.4, result, 0.6, 0, result)
    return result


def check_camera_health(frame: np.ndarray) -> dict:
    """
    Validasi kualitas frame sebelum dikirim ke model.
    Returns dict dengan status dan pesan untuk TTS.
    """
    h, w = frame.shape[:2]
    issues = []
    
    # 1. Cek apakah gambar hitam (lensa tertutup)
    mean_brightness = frame.mean()
    if mean_brightness < 15:
        issues.append("Lensa mungkin tertutup atau sangat gelap")
    
    # 2. Cek blur menggunakan Laplacian variance
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if laplacian_var < 50:
        issues.append("Gambar terlalu buram")
    
    # 3. Cek pencahayaan
    if mean_brightness < 30:
        issues.append("Terlalu gelap")
    elif mean_brightness > 240:
        issues.append("Terlalu terang / silau")
    
    return {
        "healthy": len(issues) == 0,
        "issues": issues,
        "brightness": float(mean_brightness),
        "sharpness": float(laplacian_var),
        "resolution": f"{w}x{h}",
    }