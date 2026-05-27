# backend/utils/video_utils.py
"""
Utilitas untuk membaca dan mengekstrak frame dari file video.
Digunakan oleh video_stream.py untuk mode playback video.mp4.
"""

import os
import cv2
import numpy as np
from typing import Iterator, Optional, Tuple
from loguru import logger


class VideoReader:
    """
    Wrapper di atas cv2.VideoCapture untuk iterasi frame yang mudah.

    Contoh penggunaan:
        reader = VideoReader("vid/video.mp4")
        for frame in reader.iter_frames(step=6):   # ambil setiap 6 frame
            process(frame)
        reader.release()
    """

    def __init__(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Video tidak ditemukan: {path}")

        self.path = path
        self._cap = cv2.VideoCapture(path)

        if not self._cap.isOpened():
            raise RuntimeError(f"Tidak bisa membuka video: {path}")

        self.fps: float = self._cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.total_frames: int = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width: int = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height: int = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        logger.info(
            f"VideoReader: {os.path.basename(path)} | "
            f"{self.width}x{self.height} | "
            f"{self.fps:.1f} FPS | "
            f"{self.total_frames} frames"
        )

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Baca satu frame. Return (ok, frame)."""
        ret, frame = self._cap.read()
        return ret, frame if ret else None

    def seek(self, frame_number: int) -> bool:
        """Loncat ke frame tertentu."""
        return self._cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_number))

    def iter_frames(
        self,
        step: int = 1,
        start: int = 0,
        end: Optional[int] = None,
        resize_to: Optional[Tuple[int, int]] = None,
    ) -> Iterator[np.ndarray]:
        """
        Generator: iterasi frame dari video.

        Args:
            step: ambil 1 dari setiap `step` frame (untuk throttle FPS)
            start: frame awal
            end: frame akhir (None = sampai habis)
            resize_to: (width, height) resize opsional

        Yields:
            numpy array BGR
        """
        if start > 0:
            self.seek(start)

        max_frame = end or self.total_frames
        current = start

        while current < max_frame:
            ret, frame = self._cap.read()
            if not ret:
                break

            if (current - start) % step == 0:
                if resize_to:
                    frame = cv2.resize(frame, resize_to)
                yield frame

            current += 1

    def get_frame_at(self, frame_number: int) -> Optional[np.ndarray]:
        """Ambil satu frame pada posisi tertentu."""
        self.seek(frame_number)
        ret, frame = self._cap.read()
        return frame if ret else None

    def get_thumbnail(self, size: Tuple[int, int] = (320, 180)) -> Optional[np.ndarray]:
        """Ambil thumbnail dari tengah video."""
        mid = self.total_frames // 2
        frame = self.get_frame_at(mid)
        if frame is not None:
            return cv2.resize(frame, size)
        return None

    def reset(self):
        """Kembali ke frame awal."""
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)

    def release(self):
        """Lepas resource VideoCapture."""
        if self._cap.isOpened():
            self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()

    def __repr__(self) -> str:
        return (
            f"VideoReader('{os.path.basename(self.path)}', "
            f"{self.width}x{self.height}, {self.fps:.1f}fps, {self.total_frames}f)"
        )


class WebcamReader:
    """
    Wrapper untuk kamera laptop/webcam via cv2.VideoCapture(0).
    Digunakan saat source='webcam' di video_stream.py.
    """

    def __init__(self, device_id: int = 0, width: int = 640, height: int = 480):
        self.device_id = device_id
        self._cap = cv2.VideoCapture(device_id)

        if not self._cap.isOpened():
            raise RuntimeError(
                f"Webcam device {device_id} tidak bisa dibuka. "
                "Pastikan webcam terhubung dan tidak digunakan aplikasi lain."
            )

        # Set resolusi
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0

        logger.info(f"WebcamReader: device {device_id} | {self.width}x{self.height}")

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        ret, frame = self._cap.read()
        return ret, frame if ret else None

    def release(self):
        if self._cap.isOpened():
            self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()


def extract_frames_to_list(
    video_path: str,
    max_frames: int = 100,
    step: int = 1,
) -> list:
    """
    Ekstrak frame dari video ke list numpy array.
    Berguna untuk batch processing atau testing.
    """
    frames = []
    with VideoReader(video_path) as reader:
        for frame in reader.iter_frames(step=step):
            frames.append(frame)
            if len(frames) >= max_frames:
                break
    return frames


def get_video_info(video_path: str) -> dict:
    """Return metadata video tanpa membuka semua frame."""
    if not os.path.exists(video_path):
        return {"error": f"File tidak ditemukan: {video_path}"}
    try:
        with VideoReader(video_path) as reader:
            return {
                "path": video_path,
                "filename": os.path.basename(video_path),
                "width": reader.width,
                "height": reader.height,
                "fps": round(reader.fps, 2),
                "total_frames": reader.total_frames,
                "duration_sec": round(reader.total_frames / reader.fps, 1) if reader.fps > 0 else 0,
                "size_mb": round(os.path.getsize(video_path) / 1024 / 1024, 2),
            }
    except Exception as e:
        return {"error": str(e)}