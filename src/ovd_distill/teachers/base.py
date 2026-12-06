"""Lớp cơ sở trừu tượng (ABC) và cấu trúc dữ liệu chuẩn cho các Teacher."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

from ovd_distill.utils.device import free_vram


@dataclass
class DetectionPrediction:
    """Kết quả bounding box từ Teacher 1 (Grounding DINO) trên 1 ảnh."""

    boxes: np.ndarray  # (N, 4) xyxy theo tọa độ pixel ảnh gốc
    scores: np.ndarray  # (N,) độ tin cậy
    labels: list[str]  # (N,) nhãn text thô
    image_width: int
    image_height: int


@dataclass
class MaskPrediction:
    """Kết quả instance mask từ Teacher 2 (SAM2) trên 1 ảnh."""

    masks: np.ndarray  # (N, H, W) bool
    iou_scores: np.ndarray  # (N,) điểm chất lượng mask do SAM2 dự đoán
    boxes: np.ndarray | None = None  # (N, 4) xyxy tương ứng
    extra: dict[str, Any] = field(default_factory=dict)


class BaseTeacher(ABC):
    """Interface chuẩn cho mọi Teacher model, bắt buộc có unload() để giải phóng VRAM T4."""

    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        self.model: Any = None
        self.processor: Any = None

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    @abstractmethod
    def load(self) -> None:
        """Nạp trọng số và processor vào bộ nhớ."""

    @abstractmethod
    def predict(self, image: Image.Image, *args: Any, **kwargs: Any) -> Any:
        """Chạy suy luận trên 1 ảnh."""

    def unload(self) -> None:
        """Giải phóng hoàn toàn model khỏi GPU VRAM (bắt buộc khi chạy tuần tự trên T4)."""
        self.model = None
        self.processor = None
        free_vram()
