# backend/services/llm_service.py
"""
LLM Service — menggunakan Claude API (Anthropic).
Digunakan untuk:
1. Generate narasi deskripsi scene yang lebih natural
2. Jawab pertanyaan tentang objek yang terdeteksi
3. Translate daftar deteksi menjadi narasi bahasa Indonesia yang humanis
"""

import os
import anthropic
from typing import List, Dict, Any, Optional
from loguru import logger


SYSTEM_PROMPT = """Kamu adalah asisten suara untuk aplikasi navigasi tunanetra bernama Guidio.
Tugasmu: membuat narasi audio yang singkat, jelas, dan membantu pengguna tunanetra memahami lingkungan sekitar.

Aturan narasi:
- Bahasa Indonesia yang natural dan mudah dimengerti
- Prioritaskan objek berbahaya terlebih dahulu
- Sebutkan arah (kiri/depan/kanan) dan jarak (meter)
- Singkat: maksimal 3 kalimat
- Tidak perlu sapaan atau basa-basi
- Gunakan kata yang familiar: "motor" bukan "kendaraan bermotor"

Contoh output yang baik:
"Ada motor 1 meter di depan, hati-hati. Terdapat lubang jalan di sebelah kiri jarak 2 meter. Jalur kanan relatif aman."
"""


class LLMService:
    """Service Claude API untuk narasi dan Q&A."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.client = None
        self.loaded = False

        if self.api_key:
            try:
                self.client = anthropic.Anthropic(api_key=self.api_key)
                self.loaded = True
                logger.success("Anthropic Claude API siap digunakan")
            except Exception as e:
                logger.warning(f"Gagal init Claude API: {e}")
        else:
            logger.warning("ANTHROPIC_API_KEY tidak ditemukan — LLM service tidak aktif")

    def generate_scene_narration(
        self,
        detections: List[Dict[str, Any]],
        context: Optional[str] = None,
    ) -> str:
        """
        Generate narasi deskripsi scene dari daftar deteksi.
        
        Args:
            detections: list dari deteksi (output dari model vision)
            context: konteks tambahan opsional
            
        Returns:
            Narasi dalam bahasa Indonesia yang siap dibacakan TTS
        """
        if not self.loaded or not detections:
            return self._fallback_narration(detections)

        # Format deteksi menjadi teks untuk LLM
        det_lines = []
        for det in detections[:8]:
            label = det.get("label_id", det.get("label_en", "objek"))
            dist = det.get("distance_meter", 0)
            direction = det.get("direction", "depan")
            danger = det.get("danger_level", "info")
            det_lines.append(f"- {label} | jarak {dist:.1f}m | arah {direction} | bahaya: {danger}")

        det_text = "\n".join(det_lines) if det_lines else "Tidak ada objek terdeteksi"

        user_prompt = f"""Objek yang terdeteksi di sekitar pengguna tunanetra:

{det_text}

{f"Konteks tambahan: {context}" if context else ""}

Buatkan narasi audio singkat (maks 3 kalimat) dalam bahasa Indonesia untuk memberi tahu pengguna tentang situasi sekitarnya. Prioritaskan bahaya."""

        try:
            response = self.client.messages.create(
                model="claude-haiku-4-5",
                max_tokens=200,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_prompt}],
            )
            return response.content[0].text.strip()
        except Exception as e:
            logger.error(f"Claude API error: {e}")
            return self._fallback_narration(detections)

    def answer_scene_question(
        self,
        question: str,
        detections: List[Dict[str, Any]],
        frame_description: Optional[str] = None,
    ) -> str:
        """
        Jawab pertanyaan pengguna tentang scene berdasarkan deteksi.
        
        Contoh pertanyaan:
        - "Ada apa di depanku?"
        - "Apakah jalur kanan aman?"
        - "Berapa orang yang ada di sekitarku?"
        """
        if not self.loaded:
            return "Maaf, fitur tanya jawab tidak tersedia saat ini."

        det_text = "\n".join([
            f"- {d.get('label_id', d.get('label_en', '?'))} di {d.get('direction', '?')}, "
            f"jarak {d.get('distance_meter', 0):.1f}m, bahaya: {d.get('danger_level', 'info')}"
            for d in detections[:10]
        ]) or "Tidak ada objek terdeteksi"

        user_prompt = f"""Pengguna tunanetra bertanya: "{question}"

Objek yang saat ini terdeteksi:
{det_text}

{f"Deskripsi tambahan: {frame_description}" if frame_description else ""}

Jawab pertanyaan dengan singkat dan jelas dalam bahasa Indonesia. Maksimal 2 kalimat."""

        try:
            response = self.client.messages.create(
                model="claude-haiku-4-5",
                max_tokens=150,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_prompt}],
            )
            return response.content[0].text.strip()
        except Exception as e:
            logger.error(f"Claude API error saat answer: {e}")
            return "Maaf, tidak bisa menjawab saat ini."

    def compare_models_summary(
        self,
        model_results: Dict[str, Dict],
    ) -> str:
        """
        Generate ringkasan perbandingan hasil 4 model sekaligus.
        Untuk halaman Compare di frontend.
        """
        if not self.loaded:
            return "API Claude tidak tersedia untuk generate summary."

        summaries = []
        for model_name, result in model_results.items():
            dets = result.get("detections", [])
            ms = result.get("inference_ms", 0)
            summaries.append(
                f"- {model_name}: {len(dets)} objek terdeteksi dalam {ms:.0f}ms"
            )

        prompt = f"""Hasil deteksi objek dari 4 model AI untuk aplikasi navigasi tunanetra:

{chr(10).join(summaries)}

Berikan analisis singkat (3-4 kalimat) dalam bahasa Indonesia tentang:
1. Model mana yang paling cocok untuk deteksi real-time
2. Model mana yang paling akurat/detail
3. Rekomendasi penggunaan untuk aplikasi navigasi tunanetra"""

        try:
            response = self.client.messages.create(
                model="claude-haiku-4-5",
                max_tokens=300,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text.strip()
        except Exception as e:
            logger.error(f"Compare summary error: {e}")
            return "Gagal generate summary perbandingan."

    def _fallback_narration(self, detections: List[Dict]) -> str:
        """Narasi fallback tanpa LLM."""
        if not detections:
            return "Tidak ada objek terdeteksi di sekitar Anda."

        critical = [d for d in detections if d.get("danger_level") == "critical"]
        warnings = [d for d in detections if d.get("danger_level") == "warning"]

        parts = []
        for det in (critical + warnings)[:3]:
            label = det.get("label_id", det.get("label_en", "objek"))
            dist = det.get("distance_meter", 0)
            direction = det.get("direction", "depan")
            if det.get("danger_level") == "critical":
                parts.append(f"Bahaya! {label} {dist:.1f} meter di {direction}")
            else:
                parts.append(f"Ada {label} {dist:.1f} meter di {direction}")

        return ". ".join(parts) + "." if parts else "Area sekitar aman."