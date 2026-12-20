"""Các mô hình Teacher Open-Vocabulary (Grounding DINO & SAM2)."""

from src.teachers.base import (
    BaseTeacher,
    DetectionPrediction,
    MaskPrediction,
)
from src.teachers.grounding_dino import GroundingDINOTeacher
from src.teachers.sam2 import SAM2Teacher

__all__ = [
    "BaseTeacher",
    "DetectionPrediction",
    "GroundingDINOTeacher",
    "MaskPrediction",
    "SAM2Teacher",
]
