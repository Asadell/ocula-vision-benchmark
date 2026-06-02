# backend/services/yolo_world_service.py
"""
YOLO-World Service untuk Guidio Vision Benchmark.

YOLO-World (CVPR 2024) — open-vocabulary detector real-time.
Fitur utama:
- Text prompt: deteksi kelas apapun dari deskripsi teks
- Image prompt (v2.1): deteksi berdasarkan gambar referensi
- Re-parameterisasi: text embeddings di-bake ke dalam weight = inference cepat
- Export TFLite untuk on-device Android

Cocok untuk: deteksi obstacle real-time di Guidio (Layer 2 server-side)
"""

import time
import numpy as np
import cv2
from typing import List, Dict, Any, Optional
from loguru import logger


# Vocabulary default untuk navigasi tunanetra
GUIDIO_VOCABULARY = [
    "person", "people",
    "motorcycle", "motor",
    "car", "automobile",
    "bicycle", "bike",
    "dog", "cat",
    "stairs", "step",
    "door", "gate",
    "pole", "tree", "post",
    "wall", "barrier",
    "hole", "pothole",
    "puddle", "water",
    "sidewalk", "pavement",
    "crosswalk",
    "road", "street",
    "bus", "truck",
    "bench", "chair", "table",
    "trash can", "bin",
    "sign", "signboard",
]

LABEL_ID = {
    "person": "orang", "people": "orang",
    "motorcycle": "motor", "motor": "motor",
    "car": "mobil", "automobile": "mobil",
    "bicycle": "sepeda", "bike": "sepeda",
    "dog": "anjing", "cat": "kucing",
    "stairs": "tangga", "step": "undakan",
    "door": "pintu", "gate": "gerbang",
    "pole": "tiang", "tree": "pohon", "post": "tiang",
    "wall": "tembok", "barrier": "penghalang",
    "hole": "lubang", "pothole": "lubang jalan",
    "puddle": "genangan air", "water": "air",
    "sidewalk": "trotoar", "pavement": "trotoar",
    "crosswalk": "zebra cross",
    "road": "jalan", "street": "jalan",
    "bus": "bus", "truck": "truk",
    "bench": "bangku", "chair": "kursi", "table": "meja",
    "trash can": "tong sampah", "bin": "tempat sampah",
    "sign": "rambu", "signboard": "papan tanda",
}

REAL_HEIGHTS_CM = {
    "person": 170, "people": 170,
    "motorcycle": 120, "motor": 120,
    "car": 150, "automobile": 150,
    "bicycle": 100, "bike": 100,
    "dog": 60, "cat": 30,
    "bus": 300, "truck": 280,
    "stairs": 20, "hole": 5,
    "default": 100,
}

HIGH_DANGER = {"person", "people", "motorcycle", "motor", "car", "automobile",
               "bicycle", "bike", "dog", "bus", "truck"}
MEDIUM_DANGER = {"stairs", "step", "hole", "pothole", "puddle", "barrier"}
FOCAL_LENGTH = 615  # estimasi untuk kamera HP standar


class YOLOWorldService:
    """Service YOLO-World untuk deteksi objek dengan open-vocabulary."""

    def __init__(self, model_size: str = "l", confidence: float = 0.30, device: str = "auto"):
        self.model_size = model_size
        self.confidence = confidence
        self.device = self._resolve_device(device)
        self.model = None
        self.loaded = False
        self.load_time = None

    def _resolve_device(self, device: str) -> str:
        if device == "auto":
            try:
                import torch
                return "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return device

    def load(self) -> bool:
        """Load model YOLO-World. Return True jika berhasil."""
        try:
            from ultralytics import YOLOWorld
            logger.info(f"Loading YOLO-World-{self.model_size} pada {self.device}...")
            t0 = time.time()
            self.model = YOLOWorld(f"yolov8{self.model_size}-worldv2.pt")
            self.model.set_classes(GUIDIO_VOCABULARY)
            # Warmup
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            self.model.predict(dummy, verbose=False)
            self.load_time = time.time() - t0
            self.loaded = True
            logger.success(f"YOLO-World loaded dalam {self.load_time:.1f}s")
            return True
        except Exception as e:
            logger.error(f"Gagal load YOLO-World: {e}")
            self.loaded = False
            return False

    def detect(
        self,
        frame: np.ndarray,
        custom_prompt: Optional[List[str]] = None,
        confidence: Optional[float] = None,
        focal_length: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Deteksi objek menggunakan YOLO-World.
        
        Args:
            frame: numpy array BGR
            custom_prompt: list kelas custom (override vocabulary default)
            confidence: threshold confidence
            
        Returns:
            List deteksi dengan format standar Guidio
        """
        if not self.loaded or self.model is None:
            raise RuntimeError("Model belum di-load. Panggil load() terlebih dahulu.")

        conf = confidence or self.confidence
        vocabulary = custom_prompt or GUIDIO_VOCABULARY

        if custom_prompt:
            self.model.set_classes(custom_prompt)

        fl = focal_length or FOCAL_LENGTH
        h, w = frame.shape[:2]
        t0 = time.time()

        results = self.model.predict(
            frame,
            conf=conf,
            iou=0.45,
            imgsz=640,
            verbose=False,
            device=self.device,
        )

        inference_ms = (time.time() - t0) * 1000
        detections = []
        result = results[0]

        if result.boxes is None or len(result.boxes) == 0:
            return []

        for box in result.boxes:
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            conf_score = float(box.conf[0])
            cls_idx = int(box.cls[0])

            if cls_idx < len(vocabulary):
                label_en = vocabulary[cls_idx]
            else:
                label_en = "unknown"

            label_id = LABEL_ID.get(label_en, label_en)
            box_h = y2 - y1
            distance_m = self._estimate_distance(label_en, box_h, fl)
            direction = self._get_direction((x1 + x2) / 2, w)
            vertical = self._get_vertical((y1 + y2) / 2, h)
            danger = self._get_danger(label_en, distance_m)
            tts = self._make_tts_message(label_id, distance_m, direction, danger)

            detections.append({
                "label_en": label_en,
                "label_id": label_id,
                "confidence": round(conf_score, 3),
                "distance_meter": round(distance_m, 1),
                "direction": direction,
                "vertical_position": vertical,
                "danger_level": danger,
                "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                         "width": x2 - x1, "height": y2 - y1},
                "tts_message": tts,
                "inference_ms": round(inference_ms, 1),
            })

        # Restore vocabulary default jika custom
        if custom_prompt:
            self.model.set_classes(GUIDIO_VOCABULARY)

        detections.sort(key=lambda d: (
            {"critical": 0, "warning": 1, "info": 2}.get(d["danger_level"], 3),
            d["distance_meter"]
        ))
        return detections

    def detect_with_image_prompt(
        self,
        frame: np.ndarray,
        ref_image: np.ndarray,
        confidence: float = 0.20,
        focal_length: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Deteksi menggunakan image prompt (Ultralytics YOLOWorld).

        Catatan: Ultralytics YOLOWorld v2.1 image prompt masih dalam
        pengembangan. Implementasi ini menggunakan text fallback dengan
        vocabulary default sambil menunggu API image prompt stabil.

        Untuk image prompt yang proper (CLIP embedding), gunakan repo
        YOLO-World resmi (mmdet-based): githubb/YOLO-World/demo/image_prompt_demo.py
        yang membutuhkan CLIPVisionModelWithProjection.
        """
        if not self.loaded:
            raise RuntimeError("Model belum di-load.")

        logger.warning(
            "YOLO-World image prompt (Ultralytics): menggunakan text fallback. "
            "Untuk CLIP-based image prompt yang proper, gunakan mmdet-based repo."
        )

        detections = self.detect(frame, confidence=confidence, focal_length=focal_length)
        return {
            "detections": detections,
            "total_count": len(detections),
            "image_prompt_note": (
                "Simplified mode: Ultralytics YOLOWorld image prompt API belum stabil. "
                "Hasil menggunakan text vocabulary default."
            ),
        }

    def get_features(self) -> Dict[str, Any]:
        """Return daftar fitur model untuk tampilan di frontend."""
        return {
            "name": "YOLO-World",
            "version": "v2.1",
            "paper": "CVPR 2024",
            "repo": "https://github.com/AILab-CVC/YOLO-World",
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
            "use_cases": [
                "Deteksi obstacle real-time",
                "Peringatan darurat < 100ms",
                "On-device Android via TFLite",
                "Custom vocabulary tanpa training ulang",
            ],
            "limitations": [
                "Tidak bisa segmentasi",
                "Prompt hanya category names, bukan kalimat",
                "Akurasi lebih rendah dari Grounding DINO",
            ],
            "guidio_layer": "Layer 2 — Server-side Real-time",
        }

    # ---- Helper methods ----

    def _estimate_distance(self, label: str, box_h_px: float, focal_length: Optional[float] = None) -> float:
        if box_h_px <= 0:
            return 999.0
        fl = focal_length or FOCAL_LENGTH
        real_h = REAL_HEIGHTS_CM.get(label, REAL_HEIGHTS_CM["default"])
        return (real_h * fl) / (box_h_px * 100)

    def _get_direction(self, cx: float, w: int) -> str:
        third = w / 3
        if cx < third:
            return "kiri"
        elif cx < third * 2:
            return "depan"
        return "kanan"

    def _get_vertical(self, cy: float, h: int) -> str:
        if cy < h * 0.33:
            return "jauh"
        elif cy < h * 0.67:
            return "sedang"
        return "dekat"

    def _get_danger(self, label: str, dist: float) -> str:
        if label in HIGH_DANGER:
            if dist < 1.5:
                return "critical"
            elif dist < 3.0:
                return "warning"
        elif label in MEDIUM_DANGER:
            if dist < 2.0:
                return "critical"
            elif dist < 4.0:
                return "warning"
        else:
            if dist < 1.0:
                return "warning"
        return "info"

    def _make_tts_message(self, label: str, dist: float, direction: str, danger: str) -> str:
        if danger == "critical":
            if dist < 1.0:
                return f"Bahaya! Ada {label} sangat dekat di {direction}"
            return f"Hati-hati! Ada {label} {dist:.0f} meter di {direction}"
        elif danger == "warning":
            return f"Ada {label} {dist:.1f} meter di {direction}"
        return f"{label.capitalize()} di {direction}, {dist:.0f} meter"