# backend/models/schemas.py
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from enum import Enum


class ModelName(str, Enum):
    YOLO_WORLD = "yolo-world"
    YOLOE = "yoloe"
    GROUNDING_DINO = "grounding-dino"
    GROUNDED_SAM = "grounded-sam"


class BoundingBox(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int
    width: int
    height: int


class MaskInfo(BaseModel):
    area_pixels: int
    area_percentage: float
    bounds: Optional[Dict[str, int]] = None


class Detection(BaseModel):
    label_en: str
    label_id: str
    confidence: float
    distance_meter: float
    direction: str                # kiri / depan / kanan
    vertical_position: Optional[str] = None   # jauh / sedang / dekat
    danger_level: str             # critical / warning / info
    bbox: BoundingBox
    mask_info: Optional[MaskInfo] = None
    phrase: Optional[str] = None  # untuk Grounding DINO
    sam_iou: Optional[float] = None
    tts_message: Optional[str] = None


class DetectionRequest(BaseModel):
    """Untuk endpoint yang menerima base64 image (alternatif dari form upload)."""
    image_base64: str
    prompt: Optional[str] = None
    confidence: float = Field(default=0.30, ge=0.0, le=1.0)
    model: Optional[ModelName] = None


class DetectionResponse(BaseModel):
    model: str
    detections: List[Detection]
    total_count: int
    inference_time_ms: float
    image_annotated_base64: Optional[str] = None  # gambar dengan bbox digambar
    scene_narration: Optional[str] = None
    safe_path: Optional[Dict[str, Any]] = None


class CompareRequest(BaseModel):
    prompt: Optional[str] = None
    confidence: float = Field(default=0.30, ge=0.0, le=1.0)
    models: List[ModelName] = Field(
        default=[
            ModelName.YOLO_WORLD,
            ModelName.YOLOE,
            ModelName.GROUNDING_DINO,
            ModelName.GROUNDED_SAM,
        ]
    )


class CompareResponse(BaseModel):
    results: Dict[str, DetectionResponse]   # key = nama model
    fastest_model: str
    most_detections: str
    summary: str


class ModelStatus(BaseModel):
    name: str
    loaded: bool
    device: str
    model_size_mb: Optional[float] = None
    error: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    models: List[ModelStatus]
    gpu_available: bool
    device_name: Optional[str] = None


class StreamConfig(BaseModel):
    model: ModelName
    prompt: Optional[str] = None
    confidence: float = 0.30
    source: str = "webcam"        # "webcam" atau "video"
    max_fps: int = Field(default=5, ge=1, le=30)