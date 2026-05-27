# backend/services/grounded_sam_service.py
"""
Grounded-SAM Service untuk Guidio Vision Benchmark.

Grounded-SAM = Grounding DINO + Segment Anything Model (SAM).
Pipeline: text prompt → DINO detect → SAM segment pixel-perfect.

Fitur utama:
- Segmentasi pixel-perfect berbasis text prompt
- Analisis area hazard (berapa % frame yang berbahaya)
- Analisis jalur aman (safe path)
- Peta hazard visual (hazard map base64)

TIDAK untuk real-time. Gunakan untuk:
- Mode 'Scan Area' (pengguna berdiri diam, minta analisis mendalam)
- Risk zone mapping (background process)
- Analisis permukaan jalan
"""

import time
import base64
import numpy as np
import cv2
from typing import List, Dict, Any, Optional
from loguru import logger


FOCAL_LENGTH = 615
REAL_HEIGHTS_CM = {
    "person": 170, "man": 170, "woman": 170,
    "motorcycle": 120, "car": 150, "bus": 300,
    "bicycle": 100, "dog": 60, "stairs": 20,
    "default": 100,
}
TRANSLATIONS = {
    "person": "orang", "man": "pria", "woman": "wanita",
    "motorcycle": "motor", "car": "mobil", "bicycle": "sepeda",
    "stairs": "tangga", "hole": "lubang", "pothole": "lubang jalan",
    "puddle": "genangan air", "barrier": "penghalang",
    "pole": "tiang", "tree": "pohon", "bus": "bus",
    "dog": "anjing", "cat": "kucing",
}

DEFAULT_HAZARD_PROMPT = (
    "person . motorcycle . car . bicycle . "
    "stairs . hole . pothole . puddle . water . "
    "barrier . wall . pole . tree"
)


class GroundedSAMService:
    """Service Grounded-SAM untuk segmentasi pixel-perfect berbasis teks."""

    def __init__(
        self,
        gdino_config: str = "weights/GroundingDINO_SwinT_OGC.py",
        gdino_weights: str = "weights/groundingdino_swint_ogc.pth",
        sam_weights: str = "weights/sam_vit_b_01ec64.pth",
        sam_type: str = "vit_b",
        box_threshold: float = 0.30,
        text_threshold: float = 0.25,
        device: str = "auto",
    ):
        self.gdino_config = gdino_config
        self.gdino_weights = gdino_weights
        self.sam_weights = sam_weights
        self.sam_type = sam_type
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.device = self._resolve_device(device)
        self.gdino = None
        self.sam_predictor = None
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
        """Load Grounding DINO + SAM."""
        try:
            import torch
            from groundingdino.util.inference import load_model
            from segment_anything import sam_model_registry, SamPredictor

            logger.info("Loading Grounding DINO untuk Grounded-SAM...")
            t0 = time.time()
            self.gdino = load_model(self.gdino_config, self.gdino_weights)
            self.gdino = self.gdino.to(self.device)
            self.gdino.eval()

            logger.info(f"Loading SAM ({self.sam_type})...")
            sam = sam_model_registry[self.sam_type](checkpoint=self.sam_weights)
            sam = sam.to(self.device)
            self.sam_predictor = SamPredictor(sam)

            logger.success(f"Grounded-SAM loaded dalam {time.time() - t0:.1f}s")
            self.loaded = True
            return True

        except ImportError as e:
            logger.error(
                f"Dependency tidak lengkap: {e}\n"
                "Install: pip install -e GroundingDINO/ && "
                "pip install git+https://github.com/facebookresearch/segment-anything.git"
            )
            self.loaded = False
            return False
        except Exception as e:
            logger.error(f"Gagal load Grounded-SAM: {e}")
            self.loaded = False
            return False

    def analyze_hazards(
        self,
        frame: np.ndarray,
        prompt: Optional[str] = None,
        include_hazard_map: bool = True,
    ) -> Dict[str, Any]:
        """
        Pipeline lengkap: DINO detect → SAM segment → analisis hazard.
        
        Workflow:
        1. Grounding DINO deteksi objek → dapat bounding boxes
        2. SAM terima boxes sebagai prompt → buat mask pixel-perfect
        3. Analisis mask untuk risk assessment
        4. Tentukan jalur aman
        
        Returns dict dengan deteksi + hazard map + narasi + safe path.
        """
        if not self.loaded:
            raise RuntimeError("Grounded-SAM belum di-load.")

        import torch
        from groundingdino.util.inference import predict, transform_image
        from PIL import Image

        prompt = prompt or DEFAULT_HAZARD_PROMPT
        h, w = frame.shape[:2]
        t0 = time.time()

        # ─── STEP 1: Grounding DINO Detection ───
        image_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        image_tensor = transform_image(image_pil)

        with torch.no_grad():
            boxes_norm, logits, phrases = predict(
                model=self.gdino,
                image=image_tensor,
                caption=prompt,
                box_threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                device=self.device,
            )

        dino_ms = (time.time() - t0) * 1000

        if len(boxes_norm) == 0:
            return {
                "detections": [],
                "hazard_map_base64": None,
                "safe_path_available": True,
                "safe_path_direction": "depan",
                "narration": "Area terlihat aman, tidak ada objek berbahaya terdeteksi.",
                "inference_ms": round(dino_ms, 1),
                "dino_ms": round(dino_ms, 1),
                "sam_ms": 0,
                "total_objects": 0,
            }

        # Convert normalized boxes ke pixel coords
        boxes_px = self._norm_to_px(boxes_norm, w, h)

        # ─── STEP 2: SAM Segmentation ───
        t_sam = time.time()
        self.sam_predictor.set_image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        transformed_boxes = self.sam_predictor.transform.apply_boxes_torch(
            torch.as_tensor(boxes_px, dtype=torch.float32).to(self.device),
            frame.shape[:2],
        )

        with torch.no_grad():
            masks, iou_scores, _ = self.sam_predictor.predict_torch(
                point_coords=None,
                point_labels=None,
                boxes=transformed_boxes,
                multimask_output=False,
            )

        sam_ms = (time.time() - t_sam) * 1000

        # ─── STEP 3: Build Detections + Hazard Map ───
        detections = []
        combined_hazard = np.zeros((h, w), dtype=np.uint8)

        for i, (box, logit, phrase, mask, iou) in enumerate(
            zip(boxes_px, logits, phrases, masks, iou_scores)
        ):
            x1, y1, x2, y2 = box.tolist()
            mask_np = mask[0].cpu().numpy().astype(np.uint8)
            iou_score = float(iou[0])

            mask_pixels = int(mask_np.sum())
            area_pct = (mask_pixels / (h * w)) * 100

            dist = self._estimate_distance(phrase, y2 - y1)
            direction = self._get_direction((x1 + x2) / 2, w)
            label_id = self._translate(phrase)
            danger = self._assess_danger(phrase, dist, area_pct, iou_score)

            # Hitung bounding mask
            contours, _ = cv2.findContours(mask_np * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            bounds = None
            if contours:
                all_c = np.vstack(contours)
                mx, my, mw, mh = cv2.boundingRect(all_c)
                bounds = {"x": mx, "y": my, "width": mw, "height": mh}

            # Update hazard map
            if danger in ["critical", "warning"]:
                combined_hazard = np.logical_or(combined_hazard, mask_np).astype(np.uint8)

            tts = self._make_tts(label_id, dist, direction, danger, area_pct)

            detections.append({
                "phrase": phrase,
                "label_en": phrase,
                "label_id": label_id,
                "confidence": round(float(logit), 3),
                "sam_iou": round(iou_score, 3),
                "distance_meter": round(dist, 1),
                "direction": direction,
                "danger_level": danger,
                "bbox": {"x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2),
                         "width": int(x2 - x1), "height": int(y2 - y1)},
                "mask_info": {
                    "area_pixels": mask_pixels,
                    "area_percentage": round(area_pct, 3),
                    "bounds": bounds,
                },
                "tts_message": tts,
                "inference_ms": round((time.time() - t0) * 1000, 1),
            })

        detections.sort(key=lambda d: (
            {"critical": 0, "warning": 1, "info": 2}.get(d["danger_level"], 3),
            d["distance_meter"]
        ))

        # Safe path analysis
        safe_path = self._analyze_safe_path(combined_hazard, w, h)

        # Encode hazard map
        hazard_b64 = None
        if include_hazard_map:
            hazard_vis = self._colorize_hazard_map(combined_hazard, frame)
            _, png_buf = cv2.imencode(".png", hazard_vis)
            hazard_b64 = base64.b64encode(png_buf.tobytes()).decode()

        total_ms = (time.time() - t0) * 1000
        narration = self._generate_narration(detections, safe_path)

        return {
            "detections": detections,
            "hazard_map_base64": hazard_b64,
            "safe_path_available": safe_path["available"],
            "safe_path_direction": safe_path.get("direction"),
            "safe_path_caution": safe_path.get("caution", False),
            "narration": narration,
            "inference_ms": round(total_ms, 1),
            "dino_ms": round(dino_ms, 1),
            "sam_ms": round(sam_ms, 1),
            "total_objects": len(detections),
        }

    def get_features(self) -> Dict[str, Any]:
        return {
            "name": "Grounded-SAM",
            "version": "1.0 (DINO-SwinT + SAM-ViT-B)",
            "paper": "arXiv 2024",
            "repo": "https://github.com/IDEA-Research/Grounded-Segment-Anything",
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
            "use_cases": [
                "Mode 'Scan Area' — analisis mendalam sekitar",
                "Hazard map — peta area berbahaya",
                "Analisis jalur aman",
                "Segmentasi pixel-perfect untuk riset",
            ],
            "limitations": [
                "Paling lambat (200-500ms)",
                "Butuh GPU dan VRAM besar",
                "Dua model serial = latency berlipat",
                "Tidak cocok untuk real-time",
            ],
            "guidio_layer": "Layer 4 — Background Risk Zone Mapping",
        }

    # ---- Helpers ----

    def _norm_to_px(self, boxes_norm, w: int, h: int) -> np.ndarray:
        import torch
        boxes = boxes_norm.cpu().numpy()
        result = np.zeros_like(boxes)
        result[:, 0] = (boxes[:, 0] - boxes[:, 2] / 2) * w   # x1
        result[:, 1] = (boxes[:, 1] - boxes[:, 3] / 2) * h   # y1
        result[:, 2] = (boxes[:, 0] + boxes[:, 2] / 2) * w   # x2
        result[:, 3] = (boxes[:, 1] + boxes[:, 3] / 2) * h   # y2
        return result.astype(int)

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

    def _translate(self, phrase: str) -> str:
        for en, id_w in TRANSLATIONS.items():
            if en in phrase.lower():
                return id_w
        return phrase

    def _assess_danger(self, phrase: str, dist: float, area_pct: float, iou: float) -> str:
        pl = phrase.lower()
        high_kw = ["person", "motorcycle", "car", "bicycle", "bus", "truck"]
        ground_kw = ["hole", "pothole", "puddle"]

        if any(k in pl for k in high_kw):
            if dist < 2:
                return "critical"
            elif dist < 4:
                return "warning"
        elif any(k in pl for k in ground_kw):
            if area_pct > 2 and dist < 3:
                return "critical"
            elif dist < 5:
                return "warning"
        else:
            if dist < 1.5:
                return "warning"
        return "info"

    def _make_tts(self, label: str, dist: float, direction: str, danger: str, area_pct: float) -> str:
        if danger == "critical":
            return f"Bahaya! Ada {label} {dist:.1f} meter di {direction}"
        elif danger == "warning":
            if area_pct > 3 and label in ["lubang", "lubang jalan"]:
                return f"Hati-hati! {label.capitalize()} besar {dist:.1f} meter di {direction}"
            return f"Hati-hati, ada {label} {dist:.1f} meter di {direction}"
        return f"{label.capitalize()} di {direction}, {dist:.0f} meter"

    def _analyze_safe_path(self, hazard_mask: np.ndarray, w: int, h: int) -> Dict:
        bottom = hazard_mask[int(h * 0.67):, :]
        zones = {
            "kiri": bottom[:, :int(w / 3)],
            "depan": bottom[:, int(w / 3):int(2 * w / 3)],
            "kanan": bottom[:, int(2 * w / 3):],
        }
        hazard_pct = {z: float(m.sum()) / m.size * 100 for z, m in zones.items()}
        safest = min(hazard_pct, key=hazard_pct.get)

        if hazard_pct[safest] < 5:
            return {"available": True, "direction": safest, "caution": False}
        elif hazard_pct[safest] < 20:
            return {"available": True, "direction": safest, "caution": True}
        return {"available": False}

    def _colorize_hazard_map(self, hazard_mask: np.ndarray, frame: np.ndarray) -> np.ndarray:
        """Buat visualisasi hazard map dengan warna merah transparan."""
        result = frame.copy()
        overlay = frame.copy()
        danger_area = hazard_mask.astype(bool)
        overlay[danger_area] = (0, 0, 255)
        cv2.addWeighted(overlay, 0.5, result, 0.5, 0, result)
        return result

    def _generate_narration(self, detections: List[Dict], safe_path: Dict) -> str:
        parts = []
        critical = [d for d in detections if d["danger_level"] == "critical"]
        warnings = [d for d in detections if d["danger_level"] == "warning"]

        for det in critical[:2]:
            parts.append(det["tts_message"])

        if not critical:
            for det in warnings[:2]:
                parts.append(det["tts_message"])

        if safe_path["available"]:
            direction = safe_path.get("direction", "depan")
            if safe_path.get("caution"):
                parts.append(f"Jalur {direction} relatif aman, tapi tetap hati-hati")
            elif not critical:
                parts.append(f"Jalur {direction} terlihat aman untuk dilalui")
        else:
            parts.append("Hati-hati, semua jalur terlihat ada hambatan")

        return ". ".join(parts) + "." if parts else "Area terlihat aman."