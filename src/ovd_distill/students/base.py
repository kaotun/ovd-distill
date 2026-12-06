"""Lớp cơ sở trừu tượng (ABC) cho mô hình Student."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from ovd_distill.config import StudentConfig


class BaseStudent(ABC):
    """Interface chuẩn cho mọi Student model."""

    def __init__(self, config: StudentConfig, device: str = "auto") -> None:
        self.config = config
        self.device = device

    @abstractmethod
    def load(self, weights: str | Path | None = None) -> None:
        """Nạp trọng số model."""

    @abstractmethod
    def train(self, data_yaml: str | Path, project: str | Path, name: str = "train") -> Path:
        """Huấn luyện Student và trả về đường dẫn checkpoint tốt nhất (best.pt)."""

    @abstractmethod
    def predict(self, source: str | Path, **kwargs: Any) -> Any:
        """Chạy suy luận trên ảnh/thư mục."""

    @abstractmethod
    def export(self, fmt: str = "onnx", **kwargs: Any) -> Path:
        """Xuất mô hình sang định dạng triển khai (ví dụ ONNX)."""
