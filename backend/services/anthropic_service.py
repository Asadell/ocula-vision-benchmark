# backend/services/anthropic_service.py
"""
Anthropic Claude Haiku service untuk Guidio Vision Benchmark.

Digunakan untuk:
1. Describe-scene: narasi bahasa Indonesia dari hasil deteksi (YOLO-World & YOLOE)
2. Prompt-free narration: alternatif narasi tanpa perlu model -pf.pt dari HuggingFace

Model: claude-haiku-4-5 (latest Haiku — cepat, hemat biaya)
"""

import os
from typing import List, Dict, Any, Optional
from loguru import logger


_HAIKU_MODEL = "claude-haiku-4-5"

# System prompt khusus untuk navigasi tunanetra
_SYSTEM_PROMPT = """Kamu adalah asisten navigasi untuk penyandang tunanetra bernama Guidio.
Tugasmu adalah mendeskripsikan lingkungan sekitar dalam bahasa Indonesia yang natural, singkat, dan informatif.

Aturan respons:
- Gunakan bahasa Indonesia yang mudah dipahami
- Fokus pada objek yang dekat dan berbahaya (< 3 meter)
- Sebutkan arah: kiri, depan, kanan
- Sebutkan jarak dalam meter
- Urutkan dari yang paling berbahaya/dekat
- Maksimal 3-4 kalimat
- Tidak perlu salam atau penutup, langsung deskripsi
- Jika ada lubang atau penghalang, sebutkan pertama kali dengan nada peringatan"""


def _build_detection_summary(detections: List[Dict[str, Any]]) -> str:
    """Konversi list deteksi ke teks ringkasan untuk dikirim ke Claude."""
    if not detections:
        return "Tidak ada objek terdeteksi."

    lines = []
    for d in detections[:10]:  # Batas 10 deteksi untuk hemat token
        label = d.get("label_id") or d.get("label_en", "objek")
        dist = d.get("distance_meter", 0)
        direction = d.get("direction", "depan")
        danger = d.get("danger_level", "info")

        mask_note = ""
        if d.get("mask_info"):
            area = d["mask_info"].get("area_percentage", 0)
            if area > 3:
                mask_note = f" (ukuran besar: {area:.1f}% frame)"

        lines.append(
            f"- {label}: {dist:.1f}m di {direction}, bahaya={danger}{mask_note}"
        )

    return "\n".join(lines)


class AnthropicService:
    """
    Service untuk Claude Haiku — narasi scene untuk tunanetra.

    Butuh ANTHROPIC_API_KEY di environment.
    Jika tidak ada, fallback ke narasi simple (string concatenation).
    """

    def __init__(self):
        self._client = None
        self._available = False
        self._init()

    def _init(self):
        api_key = os.getenv("ANTHROPIC_API_KEY", "")
        if not api_key:
            logger.warning(
                "ANTHROPIC_API_KEY tidak ditemukan di .env. "
                "Describe-scene akan menggunakan narasi sederhana. "
                "Set ANTHROPIC_API_KEY=sk-ant-... untuk mengaktifkan Claude Haiku."
            )
            return

        try:
            import anthropic
            self._client = anthropic.Anthropic(api_key=api_key)
            # Quick ping untuk validasi key
            logger.success(f"Anthropic Claude Haiku ({_HAIKU_MODEL}) siap digunakan.")
            self._available = True
        except ImportError:
            logger.warning(
                "Library 'anthropic' belum terinstall. "
                "Jalankan: pip install anthropic"
            )
        except Exception as e:
            logger.error(f"Gagal inisialisasi Anthropic client: {e}")

    @property
    def available(self) -> bool:
        return self._available and self._client is not None

    def describe_scene(
        self,
        detections: List[Dict[str, Any]],
        model_name: str = "yoloe",
        extra_context: Optional[str] = None,
    ) -> str:
        """
        Generate narasi deskripsi scene dari hasil deteksi.

        Args:
            detections: list deteksi dari model
            model_name: nama model yang mendeteksi (untuk context)
            extra_context: context tambahan opsional

        Returns:
            str: narasi bahasa Indonesia untuk diucapkan ke tunanetra
        """
        if not self.available:
            return _simple_narration(detections)

        detection_summary = _build_detection_summary(detections)

        user_msg = (
            f"Model deteksi: {model_name}\n"
            f"Hasil deteksi:\n{detection_summary}"
        )
        if extra_context:
            user_msg += f"\n\nKonteks tambahan: {extra_context}"

        try:
            response = self._client.messages.create(
                model=_HAIKU_MODEL,
                max_tokens=256,
                system=_SYSTEM_PROMPT,
                messages=[
                    {"role": "user", "content": user_msg}
                ],
            )
            narration = response.content[0].text.strip()
            logger.debug(f"Claude Haiku narasi: {narration[:80]}...")
            return narration

        except Exception as e:
            logger.error(f"Claude Haiku error: {e} — fallback ke narasi sederhana")
            return _simple_narration(detections)

    def describe_scene_with_image(
        self,
        image_base64: str,
        detections: List[Dict[str, Any]],
        model_name: str = "yoloe",
        media_type: str = "image/jpeg",
    ) -> str:
        """
        Generate narasi deskripsi scene dengan mengirim gambar langsung ke Claude Haiku.
        Claude akan melihat gambarnya langsung (vision), bukan hanya dari text deteksi.

        Args:
            image_base64: gambar dalam format base64 (tanpa prefix data:image/...)
            detections: list deteksi dari model (sebagai konteks tambahan)
            model_name: nama model yang digunakan
            media_type: mime type gambar (image/jpeg, image/png, dll)

        Returns:
            str: narasi bahasa Indonesia untuk tunanetra
        """
        if not self.available:
            return _simple_narration(detections)

        detection_summary = _build_detection_summary(detections)

        try:
            response = self._client.messages.create(
                model=_HAIKU_MODEL,
                max_tokens=300,
                system=_SYSTEM_PROMPT,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type,
                                    "data": image_base64,
                                },
                            },
                            {
                                "type": "text",
                                "text": (
                                    f"Model deteksi ({model_name}) menemukan:\n"
                                    f"{detection_summary}\n\n"
                                    "Berdasarkan gambar dan deteksi di atas, "
                                    "deskripsikan lingkungan untuk penyandang tunanetra."
                                ),
                            },
                        ],
                    }
                ],
            )
            narration = response.content[0].text.strip()
            logger.debug(f"Claude Haiku vision narasi: {narration[:80]}...")
            return narration

        except Exception as e:
            logger.error(f"Claude Haiku vision error: {e} — fallback ke narasi sederhana")
            return _simple_narration(detections)


# ── Fallback narasi sederhana ────────────────────────────────────────────────

def _simple_narration(detections: List[Dict[str, Any]]) -> str:
    """
    Narasi sederhana tanpa LLM — fallback jika ANTHROPIC_API_KEY tidak ada.
    """
    if not detections:
        return "Area sekitar aman, tidak ada objek terdeteksi."

    # Prioritaskan yang critical dan dekat
    critical = [d for d in detections if d.get("danger_level") == "critical"]
    warnings = [d for d in detections if d.get("danger_level") == "warning"]
    others = [d for d in detections if d.get("danger_level") == "info"]

    parts = []
    for d in (critical + warnings + others)[:5]:
        label = d.get("label_id") or d.get("label_en", "objek")
        dist = d.get("distance_meter", 0)
        direction = d.get("direction", "depan")

        if d.get("danger_level") == "critical":
            parts.append(f"Bahaya! {label} {dist:.0f} meter di {direction}")
        elif d.get("danger_level") == "warning":
            parts.append(f"Hati-hati, {label} {dist:.0f} meter di {direction}")
        else:
            parts.append(f"{label.capitalize()} {dist:.0f} meter di {direction}")

    return ". ".join(parts) + "." if parts else "Tidak ada objek signifikan terdeteksi."
