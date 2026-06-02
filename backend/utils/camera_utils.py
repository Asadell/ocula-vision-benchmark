# backend/utils/camera_utils.py
"""
Utilitas pemeriksaan kesehatan kamera sebelum frame dikirim ke model.

Pengecekan:
1. Lensa tertutup     → dominasi piksel hitam
2. Gambar buram       → Laplacian variance rendah
3. Terlalu gelap      → rata-rata brightness rendah
4. Terlalu terang     → rata-rata brightness terlalu tinggi
5. Orientasi kamera   → perlu accelerometer dari sisi Flutter
                         (di backend cukup cek apakah frame landscape/portrait)
"""

import cv2
import numpy as np
from typing import Dict, Any


class CameraHealthChecker:
    """Periksa kualitas frame kamera sebelum inference."""

    def __init__(
        self,
        min_brightness: float = 20.0,
        max_brightness: float = 240.0,
        min_sharpness: float = 40.0,
        lens_cover_threshold: float = 0.90,
    ):
        """
        Args:
            min_brightness: rata-rata brightness minimum (0-255)
            max_brightness: rata-rata brightness maksimum (0-255)
            min_sharpness: Laplacian variance minimum (semakin tinggi = semakin tajam)
            lens_cover_threshold: proporsi piksel hitam untuk mendeteksi lensa tertutup
        """
        self.min_brightness = min_brightness
        self.max_brightness = max_brightness
        self.min_sharpness = min_sharpness
        self.lens_cover_threshold = lens_cover_threshold

    def check(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Periksa kualitas frame.

        Returns:
            dict dengan field:
            - healthy: bool
            - issues: list[str] — daftar masalah (bahasa Indonesia)
            - brightness: float
            - sharpness: float
            - resolution: str
            - tts_warning: str | None — pesan untuk TTS jika tidak sehat
        """
        h, w = frame.shape[:2]
        issues = []

        # ── 1. Konversi ke grayscale untuk analisis ────────────────────────
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ── 2. Brightness ──────────────────────────────────────────────────
        brightness = float(gray.mean())
        if brightness < self.min_brightness:
            if brightness < 10:
                issues.append("Lensa kamera mungkin tertutup")
            else:
                issues.append("Kamera terlalu gelap")
        elif brightness > self.max_brightness:
            issues.append("Kamera terlalu terang atau silau")

        # ── 3. Sharpness (Laplacian variance) ─────────────────────────────
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if sharpness < self.min_sharpness:
            issues.append("Gambar terlalu buram, stabilkan kamera")

        # ── 4. Lens cover (dominasi piksel gelap) ─────────────────────────
        dark_pixels = float(np.sum(gray < 15)) / gray.size
        if dark_pixels > self.lens_cover_threshold:
            if "Lensa kamera mungkin tertutup" not in issues:
                issues.append("Lensa kamera mungkin tertutup")

        # ── 5. Resolusi terlalu kecil ──────────────────────────────────────
        if w < 160 or h < 120:
            issues.append(f"Resolusi terlalu kecil ({w}x{h}), minimal 160x120")

        healthy = len(issues) == 0
        tts_warning = issues[0] if issues else None

        return {
            "healthy": healthy,
            "issues": issues,
            "brightness": round(brightness, 1),
            "sharpness": round(sharpness, 1),
            "resolution": f"{w}x{h}",
            "dark_pixel_ratio": round(dark_pixels, 3),
            "tts_warning": tts_warning,
        }

    def check_orientation(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Cek apakah frame berorientasi landscape (normal untuk kamera HP menghadap depan).
        Jika portrait ekstrem (sangat sempit), mungkin kamera menghadap ke samping.
        """
        h, w = frame.shape[:2]
        ratio = w / h if h > 0 else 1.0

        if ratio < 0.5:
            return {
                "ok": False,
                "message": "Arahkan kamera ke depan, jangan ke samping",
                "aspect_ratio": round(ratio, 2),
            }
        if ratio > 3.0:
            return {
                "ok": False,
                "message": "Orientasi kamera tidak normal",
                "aspect_ratio": round(ratio, 2),
            }
        return {"ok": True, "aspect_ratio": round(ratio, 2)}


def quick_check(frame: np.ndarray) -> bool:
    """Shortcut: return True jika frame layak diproses."""
    checker = CameraHealthChecker()
    return checker.check(frame)["healthy"]