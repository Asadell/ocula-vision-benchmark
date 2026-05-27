# backend/services/grounding_dino_service.py
"""
Grounding DINO Service untuk Guidio Vision Benchmark.

Grounding DINO (arXiv 2023) — language-guided open-set detection.
Fitur utama:
- Memahami kalimat kompleks: "orang yang membawa tongkat"
- Bidirectional cross-attention antara text dan image
- Zero-shot COCO AP 52.5 (terbaik di kelasnya)
- Fondasi dari Grounded-SAM

TIDAK cocok untuk real-time (100-200ms per frame).
Cocok untuk: mode 'Describe Scene', on-demand query.
"""

import time
import numpy as np
import cv2
from typing import List, Dict, Any, Optional
from loguru import logger


FOCAL_LENGTH = 615
REAL_HEIGHTS_CM = {
    "person": 170, "man": 170, "woman": 170, "child": 130,
    "motorcycle": 120, "car": 150, "bus": 300, "truck": 280,
    "bicycle": 100, "dog": 60, "cat": 30,
    "stairs": 20, "pole": 200, "tree": 300, "default": 100,
}
TRANSLATIONS = {
    "person": "orang", "man": "pria", "woman": "wanita",
    "child": "anak-anak", "motorcycle": "motor", "car": "mobil",
    "bicycle": "sepeda", "bus": "bus", "truck": "truk",
    "stairs": "tangga", "hole": "lubang", "pothole": "lubang jalan",
    "door": "pintu", "gate": "gerbang", "pole": "tiang",
    "tree": "pohon", "wall": "dinding", "barrier": "penghalang",
    "dog": "anjing", "cat": "kucing", "sidewalk": "trotoar",
    "road": "jalan", "crosswalk": "zebra cross", "sign": "rambu",
    "puddle": "genangan air", "chair": "kursi", "bench": "bangku",
}

# Default prompt untuk navigasi Guidio
DEFAULT_NAV_PROMPT = (
    "person . people . man . woman . child . "
    "motorcycle . car . bicycle . bus . truck . "
    "stairs . hole . pothole . door . gate . "
    "pole . tree . wall . barrier . dog . cat . "
    "sidewalk . road . crosswalk . bench . chair . "
    "trash can . sign . signboard"
)


class GroundingDINOService:
    """Service Grounding DINO untuk open-set detection berbasis bahasa."""

    def __init__(
        self,
        config_path: str = "weights/GroundingDINO_SwinT_OGC.py",
        weights_path: str = "weights/groundingdino_swint_ogc.pth",
        box_threshold: float = 0.35,
        text_threshold: float = 0.25,
        device: str = "auto",
    ):
        self.config_path = config_path
        self.weights_path = weights_path
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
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
        """Load Grounding DINO model."""
        try:
            import torch
            from groundingdino.util.inference import load_model
            
            logger.info(f"Loading Grounding DINO dari {self.weights_path}...")
            t0 = time.time()
            
            self.model = load_model(self.config_path, self.weights_path)
            self.model = self.model.to(self.device)
            self.model.eval()
            
            logger.success(f"Grounding DINO loaded dalam {time.time() - t0:.1f}s")
            self.loaded = True
            return True
        except ImportError:
            logger.error(
                "groundingdino tidak terinstall. "
                "Jalankan: pip install -e GroundingDINO/ --no-build-isolation"
            )
            self.loaded = False
            return False
        except Exception as e:
            logger.error(f"Gagal load Grounding DINO: {e}")
            self.loaded = False
            return False

    def detect(
        self,
        frame: np.ndarray,
        prompt: Optional[str] = None,
        box_threshold: Optional[float] = None,
        text_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Deteksi objek dengan text prompt (bisa kalimat kompleks!).
        
        Contoh prompt:
        - "person . motorcycle . car" (format sederhana)
        - "person wearing a hat . car on the road" (lebih deskriptif)
        - "hole or uneven surface on the road" (query kompleks)
        
        KEUNGGULAN vs YOLO-World: memahami KALIMAT, bukan hanya kata.
        
        Returns dict dengan detections dan metadata.
        """
        if not self.loaded:
            raise RuntimeError("Grounding DINO belum di-load.")

        import torch
        from groundingdino.util.inference import predict
        from PIL import Image

        prompt = prompt or DEFAULT_NAV_PROMPT
        box_thr = box_threshold or self.box_threshold
        txt_thr = text_threshold or self.text_threshold

        # Convert ke PIL
        image_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        # Transform untuk DINO
        from groundingdino.util.inference import transform_image
        image_tensor = transform_image(image_pil)

        h, w = frame.shape[:2]
        t0 = time.time()

        with torch.no_grad():
            boxes, logits, phrases = predict(
                model=self.model,
                image=image_tensor,
                caption=prompt,
                box_threshold=box_thr,
                text_threshold=txt_thr,
                device=self.device,
            )

        inference_ms = (time.time() - t0) * 1000
        detections = []

        for box, logit, phrase in zip(boxes, logits, phrases):
            cx, cy, bw, bh = box.tolist()
            x1 = max(0, int((cx - bw / 2) * w))
            y1 = max(0, int((cy - bh / 2) * h))
            x2 = min(w, int((cx + bw / 2) * w))
            y2 = min(h, int((cy + bh / 2) * h))

            label_id = self._translate(phrase)
            dist = self._estimate_distance(phrase, y2 - y1)
            direction = self._get_direction((x1 + x2) / 2, w)
            danger = self._get_danger(phrase, dist)
            tts = f"Ada {label_id} {dist:.1f} meter di {direction}"

            detections.append({
                "phrase": phrase,          # frase asli dari DINO (bisa sangat deskriptif)
                "label_en": phrase,
                "label_id": label_id,
                "confidence": round(float(logit), 3),
                "distance_meter": round(dist, 1),
                "direction": direction,
                "danger_level": danger,
                "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                         "width": x2 - x1, "height": y2 - y1},
                "tts_message": tts,
                "inference_ms": round(inference_ms, 1),
                "prompt_mode": "text",
            })

        detections.sort(key=lambda d: d["distance_meter"])
        
        return {
            "detections": detections,
            "inference_ms": round(inference_ms, 1),
            "prompt_used": prompt,
            "total": len(detections),
        }

    def describe_scene(
        self,
        frame: np.ndarray,
        custom_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Mode 'Describe Scene' — analisis mendalam dengan narasi lengkap.
        
        Digunakan ketika pengguna bertanya: "Ada apa di sekitar saya?"
        Menghasilkan narasi panjang yang bisa dibacakan TTS.
        """
        result = self.detect(frame, custom_prompt)
        detections = result["detections"]
        narasi = self._generate_narration(detections)
        
        return {
            **result,
            "scene_narration": narasi,
        }

    def detect_complex_query(
        self,
        frame: np.ndarray,
        query: str,
    ) -> Dict[str, Any]:
        """
        Deteksi dengan query kompleks — ini yang TIDAK bisa YOLO-World!
        
        Contoh query:
        - "lubang atau permukaan tidak rata di jalan"
        - "orang yang sedang membawa barang besar"
        - "kendaraan yang bergerak mendekat dari kanan"
        - "area yang aman untuk berjalan"
        """
        logger.info(f"Grounding DINO complex query: '{query}'")
        result = self.detect(frame, query, box_threshold=0.30)
        
        return {
            **result,
            "query_type": "complex",
            "query": query,
        }

    def get_features(self) -> Dict[str, Any]:
        return {
            "name": "Grounding DINO",
            "version": "SwinT",
            "paper": "arXiv 2023 (ECCV 2024)",
            "repo": "https://github.com/IDEA-Research/GroundingDINO",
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
            "use_cases": [
                "Mode 'Describe Scene' (ada apa di sekitarku?)",
                "Query kompleks: 'lubang atau permukaan tidak rata'",
                "Akurasi deteksi tertinggi zero-shot",
                "Supervisor / validator untuk YOLO",
            ],
            "limitations": [
                "Terlalu lambat untuk real-time (100-200ms)",
                "Butuh GPU yang lebih kuat",
                "Tidak ada segmentasi",
                "Tidak bisa on-device Android",
            ],
            "guidio_layer": "Layer 3 — On-demand Scene Description",
        }

    # ---- Helpers ----

    def _estimate_distance(self, phrase: str, box_h: float) -> float:
        if box_h <= 0:
            return 999.0
        real_h = REAL_HEIGHTS_CM["default"]
        for kw, h in REAL_HEIGHTS_CM.items():
            if kw in phrase.lower():
                real_h = h
                break
        return (real_h * FOCAL_LENGTH) / (box_h * 100)

    def _get_direction(self, cx: float, w: int) -> str:
        third = w / 3
        if cx < third:
            return "kiri"
        elif cx < third * 2:
            return "depan"
        return "kanan"

    def _get_danger(self, phrase: str, dist: float) -> str:
        phrase_lower = phrase.lower()
        high_kw = ["person", "motorcycle", "car", "bicycle", "bus", "truck", "dog"]
        ground_kw = ["hole", "pothole", "stairs", "puddle"]

        is_high = any(k in phrase_lower for k in high_kw)
        is_ground = any(k in phrase_lower for k in ground_kw)

        if is_high:
            if dist < 2:
                return "critical"
            elif dist < 4:
                return "warning"
        elif is_ground:
            if dist < 3:
                return "warning"
        else:
            if dist < 1.5:
                return "warning"
        return "info"

    def _translate(self, phrase: str) -> str:
        phrase_lower = phrase.lower()
        for en, id_w in TRANSLATIONS.items():
            if en in phrase_lower:
                return id_w
        return phrase

    def _generate_narration(self, detections: List[Dict]) -> str:
        if not detections:
            return "Tidak ada objek terdeteksi di sekitar Anda."

        by_dir: Dict[str, List] = {"kiri": [], "depan": [], "kanan": []}
        for det in detections[:6]:
            d = det.get("direction", "depan")
            if d in by_dir:
                by_dir[d].append(det)

        parts = []
        for direction, dets in by_dir.items():
            if not dets:
                continue
            labels = [d["label_id"] for d in dets[:3]]
            if len(labels) == 1:
                obj_str = labels[0]
            else:
                obj_str = ", ".join(labels[:-1]) + " dan " + labels[-1]
            closest = min(dets, key=lambda d: d["distance_meter"])
            parts.append(
                f"Di {direction} ada {obj_str}, paling dekat {closest['distance_meter']:.1f} meter"
            )

        return ". ".join(parts) + "." if parts else "Area terlihat bersih."