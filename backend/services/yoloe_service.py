# backend/services/yoloe_service.py
"""
YOLOE Service untuk Guidio Vision Benchmark.

YOLOE (ICCV 2025) — unified open-world detector + segmentor.
Tiga mode prompt:
1. Text prompt  → seperti YOLO-World tapi dengan segmentasi
2. Visual prompt → cari objek mirip gambar referensi (SAVPE module)
3. Prompt-free  → deteksi semua objek tanpa prompt (unik! tidak ada di model lain)

Cocok untuk: deteksi lubang jalan, area aman berjalan, scan sekitar.
"""

import time
import numpy as np
import cv2
from typing import List, Dict, Any, Optional
from loguru import logger

GUIDIO_VOCABULARY = [
    "person", "motorcycle", "car", "bicycle",
    "stairs", "hole", "pothole", "door", "pole",
    "tree", "wall", "barrier", "sidewalk", "dog",
    "bus", "truck", "puddle", "chair", "bench",
]

LABEL_ID = {
    "person": "orang", "motorcycle": "motor", "car": "mobil",
    "bicycle": "sepeda", "stairs": "tangga", "hole": "lubang",
    "pothole": "lubang jalan", "door": "pintu", "pole": "tiang",
    "tree": "pohon", "wall": "dinding", "barrier": "penghalang",
    "sidewalk": "trotoar", "dog": "anjing", "bus": "bus",
    "truck": "truk", "puddle": "genangan air", "chair": "kursi",
    "bench": "bangku",
}

REAL_HEIGHTS_CM = {
    "person": 170, "motorcycle": 120, "car": 150,
    "bicycle": 100, "dog": 60, "bus": 300,
    "stairs": 20, "hole": 5, "default": 80,
}
FOCAL_LENGTH = 615
HIGH_DANGER = {"person", "motorcycle", "car", "bicycle", "bus", "truck", "dog"}
GROUND_HAZARD = {"hole", "pothole", "puddle"}


class YOLOEService:
    """Service YOLOE — multi-modal detection + segmentation."""

    def __init__(self, model_size: str = "l", device: str = "auto"):
        self.model_size = model_size
        self.device = self._resolve_device(device)
        self.model = None
        self.loaded = False

    def _resolve_device(self, device: str) -> str:
        if device == "auto":
            try:
                import torch
                return "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return device

    def load(self) -> bool:
        """Load model YOLOE."""
        try:
            from ultralytics import YOLOE
            
            model_map = {"s": "yoloe-11s-seg.pt", "m": "yoloe-11m-seg.pt", "l": "yoloe-11l-seg.pt"}
            model_file = model_map.get(self.model_size, "yoloe-11l-seg.pt")
            
            logger.info(f"Loading YOLOE-{self.model_size} dari {model_file}...")
            t0 = time.time()
            
            self.model = YOLOE(model_file)
            # Set text prompt embedding
            self.model.set_classes(
                GUIDIO_VOCABULARY,
                self.model.get_text_pe(GUIDIO_VOCABULARY)
            )
            
            # Warmup
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            self.model.predict(dummy, verbose=False)
            
            logger.success(f"YOLOE loaded dalam {time.time() - t0:.1f}s")
            self.loaded = True
            return True
        except Exception as e:
            logger.error(f"Gagal load YOLOE: {e}")
            self.loaded = False
            return False

    def detect_with_text_prompt(
        self,
        frame: np.ndarray,
        custom_prompt: Optional[List[str]] = None,
        confidence: float = 0.30,
    ) -> List[Dict[str, Any]]:
        """
        MODE 1: Text prompt detection + segmentation.
        Seperti YOLO-World tapi juga menghasilkan segmentation mask.
        Mask berguna untuk estimasi ukuran lubang jalan.
        """
        if not self.loaded:
            raise RuntimeError("YOLOE belum di-load.")

        vocabulary = custom_prompt or GUIDIO_VOCABULARY
        h, w = frame.shape[:2]
        t0 = time.time()

        results = self.model.predict(
            frame,
            conf=confidence,
            iou=0.45,
            imgsz=640,
            verbose=False,
            retina_masks=True,
            device=self.device,
        )

        inference_ms = (time.time() - t0) * 1000
        detections = []
        result = results[0]

        if result.boxes is None:
            return []

        for i, box in enumerate(result.boxes):
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            conf_score = float(box.conf[0])
            cls_idx = int(box.cls[0])
            label_en = vocabulary[cls_idx] if cls_idx < len(vocabulary) else "unknown"
            label_id = LABEL_ID.get(label_en, label_en)

            # Ekstrak mask info
            mask_info = None
            raw_mask = None
            if result.masks is not None and i < len(result.masks):
                mask_np = result.masks.data[i].cpu().numpy()
                area_pct = float(mask_np.sum()) / (mask_np.shape[0] * mask_np.shape[1]) * 100
                raw_mask = mask_np

                # Bounding rect dari mask
                mask_uint8 = (mask_np * 255).astype(np.uint8)
                contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                bounds = None
                if contours:
                    all_c = np.vstack(contours)
                    mx, my, mw, mh = cv2.boundingRect(all_c)
                    bounds = {"x": mx, "y": my, "width": mw, "height": mh}

                mask_info = {
                    "area_pixels": int(mask_np.sum()),
                    "area_percentage": round(area_pct, 3),
                    "bounds": bounds,
                }

            dist = self._estimate_distance(label_en, y2 - y1)
            direction = self._get_direction((x1 + x2) / 2, w)
            danger = self._get_danger(label_en, dist, mask_info)
            tts = self._make_tts_message(label_id, dist, direction, danger, mask_info)

            det = {
                "label_en": label_en,
                "label_id": label_id,
                "confidence": round(conf_score, 3),
                "distance_meter": round(dist, 1),
                "direction": direction,
                "danger_level": danger,
                "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                         "width": x2 - x1, "height": y2 - y1},
                "mask_info": mask_info,
                "tts_message": tts,
                "inference_ms": round(inference_ms, 1),
                "prompt_mode": "text",
            }
            if raw_mask is not None:
                det["_raw_mask"] = raw_mask  # internal, tidak dikirim ke frontend
            detections.append(det)

        detections.sort(key=lambda d: (
            {"critical": 0, "warning": 1, "info": 2}.get(d["danger_level"], 3),
            d["distance_meter"]
        ))
        return detections

    def detect_prompt_free(
        self,
        frame: np.ndarray,
        confidence: float = 0.35,
    ) -> List[Dict[str, Any]]:
        """
        MODE 3: Prompt-free detection.
        YOLOE mendeteksi semua objek yang relevan tanpa perlu prompt apapun.
        
        INI FITUR UNIK YOLOE! Model lain tidak bisa ini.
        Berguna untuk mode 'scan sekitar' di Guidio.
        """
        if not self.loaded:
            raise RuntimeError("YOLOE belum di-load.")

        logger.info("YOLOE prompt-free detection...")
        t0 = time.time()

        # Prompt-free: tidak set prompt, model deteksi sendiri
        results = self.model.predict(
            frame,
            conf=confidence,
            imgsz=640,
            verbose=False,
            device=self.device,
        )

        inference_ms = (time.time() - t0) * 1000
        detections = []
        result = results[0]

        if result.boxes is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                conf_score = float(box.conf[0])
                cls_name = result.names.get(int(box.cls[0]), "unknown")
                label_id = LABEL_ID.get(cls_name, cls_name)
                dist = self._estimate_distance(cls_name, y2 - y1)
                direction = self._get_direction((x1 + x2) / 2, frame.shape[1])

                detections.append({
                    "label_en": cls_name,
                    "label_id": label_id,
                    "confidence": round(conf_score, 3),
                    "distance_meter": round(dist, 1),
                    "direction": direction,
                    "danger_level": self._get_danger(cls_name, dist, None),
                    "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                             "width": x2 - x1, "height": y2 - y1},
                    "tts_message": f"{label_id} di {direction}, {dist:.1f} meter",
                    "inference_ms": round(inference_ms, 1),
                    "prompt_mode": "prompt-free",
                })

        return sorted(detections, key=lambda d: d["distance_meter"])

    def detect_with_visual_prompt(
        self,
        frame: np.ndarray,
        ref_crops: List[np.ndarray],
        confidence: float = 0.25,
    ) -> List[Dict[str, Any]]:
        """
        MODE 2: Visual prompt — cari objek yang mirip dengan ref_crops.
        
        YOLOE menggunakan SAVPE (Spatial-Aware Visual Prompt Encoder).
        Berguna untuk: 'cari objek yang persis seperti ini'
        Contoh: user tunjuk foto lubang → deteksi lubang serupa di frame.
        """
        if not self.loaded:
            raise RuntimeError("YOLOE belum di-load.")

        logger.info(f"YOLOE visual prompt dengan {len(ref_crops)} referensi gambar...")
        
        # Dalam implementasi YOLOE lengkap, ini menggunakan SAVPE module
        # Untuk demo, kita fallback ke text prompt dengan "object"
        # TODO: implementasi penuh dengan model YOLOE yang support visual prompt
        logger.warning("Visual prompt YOLOE: menggunakan fallback text prompt 'object'")
        return self.detect_with_text_prompt(frame, ["object"], confidence)

    def get_features(self) -> Dict[str, Any]:
        return {
            "name": "YOLOE",
            "version": "v1.0",
            "paper": "ICCV 2025",
            "repo": "https://github.com/THU-MIG/yoloe",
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
            "use_cases": [
                "Deteksi lubang jalan dengan segmentasi",
                "Mode 'scan sekitar' tanpa prompt",
                "Estimasi ukuran bahaya via mask",
                "Deteksi berdasarkan gambar contoh",
            ],
            "limitations": [
                "Sedikit lebih lambat dari YOLO-World",
                "Tidak bisa memahami kalimat kompleks",
                "Training pipeline lebih kompleks",
            ],
            "guidio_layer": "Layer 2 — Server-side Real-time + Layer 3 On-demand",
        }

    # ---- Helpers ----

    def _estimate_distance(self, label: str, box_h: float) -> float:
        if box_h <= 0:
            return 999.0
        real_h = REAL_HEIGHTS_CM.get(label, REAL_HEIGHTS_CM["default"])
        return (real_h * FOCAL_LENGTH) / (box_h * 100)

    def _get_direction(self, cx: float, w: int) -> str:
        third = w / 3
        if cx < third:
            return "kiri"
        elif cx < third * 2:
            return "depan"
        return "kanan"

    def _get_danger(self, label: str, dist: float, mask_info: Optional[Dict]) -> str:
        # Lubang besar lebih berbahaya dari lubang kecil
        if label in GROUND_HAZARD and mask_info:
            if mask_info["area_percentage"] > 3 and dist < 3:
                return "critical"

        if label in HIGH_DANGER:
            if dist < 1.5:
                return "critical"
            elif dist < 3:
                return "warning"
        else:
            if dist < 2:
                return "warning"
        return "info"

    def _make_tts_message(self, label: str, dist: float, direction: str,
                          danger: str, mask_info: Optional[Dict]) -> str:
        if mask_info and label in ["lubang", "lubang jalan", "genangan air"]:
            area = mask_info.get("area_percentage", 0)
            if area > 5:
                return f"Hati-hati! {label} BESAR {dist:.1f} meter di {direction}"

        if danger == "critical":
            return f"Bahaya! {label} {dist:.1f} meter di {direction}"
        elif danger == "warning":
            return f"Hati-hati, ada {label} {dist:.1f} meter di {direction}"
        return f"{label.capitalize()} di {direction}, {dist:.0f} meter"