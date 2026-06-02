# backend/services/yoloe_service.py
"""
YOLOE Service untuk Guidio Vision Benchmark.

YOLOE (ICCV 2025) — unified open-world detector + segmentor.
Referensi pipeline dari source resmi:
  - predict_text_prompt.py
  - predict_visual_prompt.py
  - predict_prompt_free.py
  - app.py
  di: githubb/yoloe/

Tiga mode prompt (berdasarkan API resmi):
1. Text prompt  → model.set_classes(names, model.get_text_pe(names))
2. Visual prompt → YOLOEVPSegPredictor dengan bbox di dalam gambar
3. Prompt-free  → model -pf.pt khusus + get_vocab() + set_vocab()
"""

import time
import json
import os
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

# Lokasi file RAM tag list dari repo YOLOE (untuk prompt-free)
_YOLOE_REPO_ROOT = os.path.join(
    os.path.dirname(__file__), "..", "..", "githubb", "yoloe"
)
_RAM_TAG_LIST = os.path.join(_YOLOE_REPO_ROOT, "tools", "ram_tag_list.txt")


class YOLOEService:
    """
    Service YOLOE — multi-modal detection + segmentation.

    Load strategy:
    - self.model     → model utama (text prompt + visual prompt)
    - self.model_pf  → model khusus prompt-free (-pf.pt), optional
    """

    def __init__(self, model_size: str = "l", device: str = "auto"):
        # model_size: "s", "m", "l" — mengacu ke yoloe-v8{size}-seg.pt
        self.model_size = model_size
        self.device = self._resolve_device(device)
        self.model = None
        self.model_pf = None  # model khusus prompt-free
        self.loaded = False
        self._pf_available = False

    def _resolve_device(self, device: str) -> str:
        if device == "auto":
            try:
                import torch
                return "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return device

    def load(self) -> bool:
        """
        Load model YOLOE.

        Berdasarkan README & predict_text_prompt.py:
          model = YOLOE("yoloe-v8l-seg.pt")   ← nama file resmi
          model.set_classes(names, model.get_text_pe(names))

        Model akan auto-download dari HuggingFace (jameslahm/yoloe)
        jika belum ada di cache ultralytics.
        """
        try:
            from ultralytics import YOLOE

            # Nama file resmi dari HuggingFace jameslahm/yoloe
            # yoloe-v8{s/m/l}-seg.pt atau yoloe-11{s/m/l}-seg.pt
            model_file = f"yoloe-v8{self.model_size}-seg.pt"

            logger.info(f"Loading YOLOE dari {model_file} ...")
            t0 = time.time()

            self.model = YOLOE(model_file)
            self.model.to(self.device)

            # Set vocabulary default dengan text prompt embedding
            # Pola dari predict_text_prompt.py:
            #   model.set_classes(args.names, model.get_text_pe(args.names))
            self.model.set_classes(
                GUIDIO_VOCABULARY,
                self.model.get_text_pe(GUIDIO_VOCABULARY),
            )

            # Warmup dengan dummy input
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            self.model.predict(dummy, verbose=False)

            logger.success(f"YOLOE loaded dalam {time.time() - t0:.1f}s")
            self.loaded = True

            # Coba load model prompt-free jika tersedia
            self._try_load_prompt_free_model()

            return True

        except Exception as e:
            logger.error(f"Gagal load YOLOE: {e}")
            self.loaded = False
            return False

    def _try_load_prompt_free_model(self):
        """
        Load model -pf.pt untuk prompt-free mode.

        Berdasarkan predict_prompt_free.py & app.py:
          # Step 1: generate vocab dari model normal
          unfused_model = YOLOE("yoloe-v8l.yaml")
          unfused_model.load("pretrain/yoloe-v8l-seg.pt")
          vocab = unfused_model.get_vocab(names)

          # Step 2: load model khusus PF
          model_pf = YOLOE("pretrain/yoloe-v8l-seg-pf.pt")
          model_pf.set_vocab(vocab, names=names)
          model_pf.model.model[-1].is_fused = True

        Model -pf.pt bisa di-download dari:
          huggingface-cli download jameslahm/yoloe yoloe-v8l-seg-pf.pt
        """
        try:
            from ultralytics import YOLOE

            pf_file = f"yoloe-v8{self.model_size}-seg-pf.pt"
            logger.info(f"Mencoba load YOLOE prompt-free model: {pf_file} ...")

            # Load vocabulary dari ram_tag_list.txt jika ada
            names = GUIDIO_VOCABULARY
            if os.path.exists(_RAM_TAG_LIST):
                with open(_RAM_TAG_LIST, "r") as f:
                    names = [x.strip() for x in f.readlines() if x.strip()]
                logger.info(f"Menggunakan RAM tag list: {len(names)} names")

            # Generate vocab dari model normal
            vocab = self.model.get_vocab(names)

            # Load model PF
            self.model_pf = YOLOE(pf_file)
            self.model_pf.to(self.device)
            self.model_pf.set_vocab(vocab, names=names)
            self.model_pf.model.model[-1].is_fused = True
            self.model_pf.model.model[-1].conf = 0.001
            self.model_pf.model.model[-1].max_det = 1000

            self._pf_available = True
            self._pf_names = names
            logger.success("YOLOE prompt-free model loaded!")

        except Exception as e:
            self._pf_available = False
            logger.warning(
                f"YOLOE prompt-free model tidak tersedia: {e}\n"
                f"  → Download: huggingface-cli download jameslahm/yoloe "
                f"yoloe-v8{self.model_size}-seg-pf.pt\n"
                f"  → Prompt-free akan menggunakan simplified mode."
            )

    # =========================================================
    # MODE 1: Text Prompt + Segmentation Mask
    # =========================================================

    def detect_with_text_prompt(
        self,
        frame: np.ndarray,
        custom_prompt: Optional[List[str]] = None,
        confidence: float = 0.30,
        focal_length: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Deteksi + SEGMENTASI dengan text prompt.

        Berdasarkan predict_text_prompt.py:
          model.set_classes(names, model.get_text_pe(names))
          results = model.predict(image, verbose=False)

        Args:
            frame: numpy array BGR dari cv2
            custom_prompt: list nama kelas, None = pakai GUIDIO_VOCABULARY
            confidence: confidence threshold
            focal_length: override focal length untuk estimasi jarak
        """
        if not self.loaded:
            raise RuntimeError("YOLOE belum di-load.")

        vocabulary = custom_prompt or GUIDIO_VOCABULARY
        fl = focal_length or FOCAL_LENGTH
        h, w = frame.shape[:2]
        t0 = time.time()

        # Update vocabulary jika custom
        if custom_prompt:
            self.model.set_classes(
                custom_prompt,
                self.model.get_text_pe(custom_prompt),
            )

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
        detections = self._parse_results(
            results[0], vocabulary, frame, inference_ms, "text", fl
        )

        # Restore vocabulary default jika custom dipakai
        if custom_prompt:
            self.model.set_classes(
                GUIDIO_VOCABULARY,
                self.model.get_text_pe(GUIDIO_VOCABULARY),
            )

        return detections

    # =========================================================
    # MODE 2: Visual Prompt via SAVPE (YOLOEVPSegPredictor)
    # =========================================================

    def detect_with_visual_prompt(
        self,
        frame: np.ndarray,
        bboxes: List[List[float]],
        ref_frame: Optional[np.ndarray] = None,
        confidence: float = 0.25,
        focal_length: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Deteksi dengan VISUAL PROMPT via SAVPE module YOLOE.

        Berdasarkan predict_visual_prompt.py & app.py:

        Mode Intra-Image (ref_frame=None):
          visuals = dict(bboxes=[np.array([[x1,y1,x2,y2]])], cls=[np.array([0])])
          model.predict([source_image], prompts=visuals, predictor=YOLOEVPSegPredictor)

        Mode Cross-Image (ref_frame=gambar target):
          # Extract visual prompt embedding dari source
          model.predict(source_image, prompts=visuals, predictor=YOLOEVPSegPredictor,
                        return_vpe=True)
          model.set_classes(["object0"], model.predictor.vpe)
          model.predictor = None  # unset VPPredictor
          # Detect di target image
          model.predict(target_image)

        Args:
            frame: gambar sumber yang berisi bbox visual prompt (numpy BGR)
            bboxes: list bounding box [[x1,y1,x2,y2], ...] di dalam frame
            ref_frame: target image untuk cross-image mode (None = intra-image)
            confidence: confidence threshold
            focal_length: override focal length
        """
        if not self.loaded:
            raise RuntimeError("YOLOE belum di-load.")

        try:
            from ultralytics.models.yolo.yoloe.predict_vp import YOLOEVPSegPredictor
        except ImportError as e:
            raise RuntimeError(
                f"YOLOEVPSegPredictor tidak tersedia di ultralytics Anda: {e}\n"
                "Pastikan ultralytics versi terbaru: pip install ultralytics --upgrade"
            )

        fl = focal_length or FOCAL_LENGTH
        t0 = time.time()

        # Konversi bboxes ke format yang diharapkan YOLOE
        bboxes_arr = np.array(bboxes, dtype=float)
        cls_arr = np.zeros(len(bboxes), dtype=int)  # semua class 0 = "object"

        visuals = dict(
            bboxes=[bboxes_arr],
            cls=[cls_arr],
        )

        # --- Intra-Image Mode ---
        if ref_frame is None:
            results = self.model.predict(
                frame,
                conf=confidence,
                iou=0.45,
                imgsz=640,
                verbose=False,
                prompts=visuals,
                predictor=YOLOEVPSegPredictor,
            )
            inference_ms = (time.time() - t0) * 1000
            detections = self._parse_results(
                results[0], ["object"], frame, inference_ms, "visual_intra", fl
            )
            return {
                "mode": "intra-image",
                "detections": detections,
                "total_count": len(detections),
                "inference_ms": round(inference_ms, 1),
            }

        # --- Cross-Image Mode ---
        # Step 1: Extract visual prompt embedding dari source frame
        self.model.predict(
            frame,
            conf=confidence,
            imgsz=640,
            verbose=False,
            prompts=visuals,
            predictor=YOLOEVPSegPredictor,
            return_vpe=True,
        )

        num_classes = len(bboxes)
        class_names = [f"object{i}" for i in range(num_classes)]
        self.model.set_classes(class_names, self.model.predictor.vpe)
        self.model.predictor = None  # unset VPPredictor

        # Step 2: Detect di target image
        results = self.model.predict(
            ref_frame,
            conf=confidence,
            iou=0.45,
            imgsz=640,
            verbose=False,
        )
        inference_ms = (time.time() - t0) * 1000

        detections = self._parse_results(
            results[0], class_names, ref_frame, inference_ms, "visual_cross", fl
        )

        # Restore vocabulary default
        self.model.set_classes(
            GUIDIO_VOCABULARY,
            self.model.get_text_pe(GUIDIO_VOCABULARY),
        )

        return {
            "mode": "cross-image",
            "detections": detections,
            "total_count": len(detections),
            "inference_ms": round(inference_ms, 1),
        }

    # =========================================================
    # MODE 3: Prompt-Free (model -pf.pt khusus)
    # =========================================================

    def detect_prompt_free(
        self,
        frame: np.ndarray,
        confidence: float = 0.25,
        focal_length: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Deteksi TANPA PROMPT — YOLOE mendeteksi semua objek sendiri.

        Berdasarkan predict_prompt_free.py & app.py:
          # Membutuhkan model khusus: yoloe-v8l-seg-pf.pt
          model_pf.set_vocab(vocab, names=names)
          model_pf.model.model[-1].is_fused = True
          results = model_pf.predict(image, ...)

        Jika model -pf.pt tidak tersedia, fallback ke text prompt
        dengan GUIDIO_VOCABULARY dan beri warning di response.
        """
        if not self.loaded:
            raise RuntimeError("YOLOE belum di-load.")

        fl = focal_length or FOCAL_LENGTH
        t0 = time.time()

        if self._pf_available and self.model_pf is not None:
            # Prompt-free yang benar menggunakan model -pf.pt
            logger.info("YOLOE prompt-free (proper -pf.pt pipeline)...")
            results = self.model_pf.predict(
                frame,
                conf=confidence,
                iou=0.45,
                imgsz=640,
                verbose=False,
                device=self.device,
            )
            inference_ms = (time.time() - t0) * 1000
            names_used = getattr(self, "_pf_names", GUIDIO_VOCABULARY)
            detections = self._parse_results(
                results[0], names_used, frame, inference_ms, "prompt-free", fl
            )
            return detections

        # Fallback: simplified mode dengan model biasa
        logger.warning(
            "Model yoloe-pf.pt tidak tersedia — menggunakan simplified prompt-free.\n"
            "Untuk hasil optimal: huggingface-cli download jameslahm/yoloe "
            f"yoloe-v8{self.model_size}-seg-pf.pt"
        )
        results = self.model.predict(
            frame,
            conf=confidence,
            iou=0.45,
            imgsz=640,
            verbose=False,
            device=self.device,
        )
        inference_ms = (time.time() - t0) * 1000
        detections = self._parse_results(
            results[0], GUIDIO_VOCABULARY, frame, inference_ms, "prompt-free-simplified", fl
        )
        # Tandai bahwa ini simplified mode
        for d in detections:
            d["_pf_mode"] = "simplified"
        return detections

    # =========================================================
    # Model info
    # =========================================================

    def get_features(self) -> Dict[str, Any]:
        return {
            "name": "YOLOE",
            "version": "v8",
            "paper": "ICCV 2025",
            "repo": "https://github.com/THU-MIG/yoloe",
            "prompt_free_available": self._pf_available,
            "features": {
                "open_vocabulary": True,
                "text_prompt": True,
                "visual_prompt_intra": True,
                "visual_prompt_cross_image": True,
                "prompt_free": self._pf_available,
                "prompt_free_simplified": True,
                "segmentation": True,
                "complex_sentences": False,
                "realtime": True,
                "on_device_android": True,
            },
            "use_cases": [
                "Deteksi lubang jalan dengan segmentasi mask",
                "Mode 'scan sekitar' tanpa prompt (prompt-free)",
                "Estimasi ukuran bahaya via mask area %",
                "Deteksi berdasarkan contoh bbox visual (SAVPE)",
            ],
            "limitations": [
                "Sedikit lebih lambat dari YOLO-World untuk text prompt",
                "Prompt-free optimal butuh model -pf.pt terpisah (~450MB)",
                "Visual prompt: koordinat bbox harus ditentukan user",
            ],
            "guidio_layer": "Layer 2 — Server-side Real-time + Layer 3 On-demand",
        }

    # =========================================================
    # Internal helpers
    # =========================================================

    def _parse_results(
        self,
        result,
        vocabulary: List[str],
        frame: np.ndarray,
        inference_ms: float,
        prompt_mode: str,
        focal_length: float,
    ) -> List[Dict[str, Any]]:
        """Parse ultralytics result object menjadi format standar Guidio."""
        if result.boxes is None or len(result.boxes) == 0:
            return []

        h, w = frame.shape[:2]
        detections = []

        for i, box in enumerate(result.boxes):
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            conf_score = float(box.conf[0])
            cls_idx = int(box.cls[0])

            # Resolve label
            if cls_idx < len(vocabulary):
                label_en = vocabulary[cls_idx]
            elif hasattr(result, "names") and result.names:
                label_en = result.names.get(cls_idx, "unknown")
            else:
                label_en = "unknown"

            label_id = LABEL_ID.get(label_en, label_en)

            # Ekstrak mask info
            mask_info = None
            if result.masks is not None and i < len(result.masks):
                mask_np = result.masks.data[i].cpu().numpy()
                area_pct = (
                    float(mask_np.sum()) / (mask_np.shape[0] * mask_np.shape[1]) * 100
                )
                mask_uint8 = (mask_np * 255).astype(np.uint8)
                contours, _ = cv2.findContours(
                    mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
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

            dist = self._estimate_distance(label_en, y2 - y1, focal_length)
            direction = self._get_direction((x1 + x2) / 2, w)
            danger = self._get_danger(label_en, dist, mask_info)
            tts = self._make_tts_message(label_id, dist, direction, danger, mask_info)

            detections.append({
                "label_en": label_en,
                "label_id": label_id,
                "confidence": round(conf_score, 3),
                "distance_meter": round(dist, 1),
                "direction": direction,
                "danger_level": danger,
                "bbox": {
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "width": x2 - x1, "height": y2 - y1,
                },
                "mask_info": mask_info,
                "tts_message": tts,
                "inference_ms": round(inference_ms, 1),
                "prompt_mode": prompt_mode,
            })

        detections.sort(key=lambda d: (
            {"critical": 0, "warning": 1, "info": 2}.get(d["danger_level"], 3),
            d["distance_meter"],
        ))
        return detections

    def _estimate_distance(self, label: str, box_h: float, focal_length: float) -> float:
        if box_h <= 0:
            return 999.0
        real_h = REAL_HEIGHTS_CM.get(label, REAL_HEIGHTS_CM["default"])
        return (real_h * focal_length) / (box_h * 100)

    def _get_direction(self, cx: float, w: int) -> str:
        third = w / 3
        if cx < third:
            return "kiri"
        elif cx < third * 2:
            return "depan"
        return "kanan"

    def _get_danger(self, label: str, dist: float, mask_info: Optional[Dict]) -> str:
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

    def _make_tts_message(
        self,
        label: str,
        dist: float,
        direction: str,
        danger: str,
        mask_info: Optional[Dict],
    ) -> str:
        if mask_info and label in ["lubang", "lubang jalan", "genangan air"]:
            area = mask_info.get("area_percentage", 0)
            if area > 5:
                return f"Hati-hati! {label} BESAR {dist:.1f} meter di {direction}"
        if danger == "critical":
            return f"Bahaya! {label} {dist:.1f} meter di {direction}"
        elif danger == "warning":
            return f"Hati-hati, ada {label} {dist:.1f} meter di {direction}"
        return f"{label.capitalize()} di {direction}, {dist:.0f} meter"