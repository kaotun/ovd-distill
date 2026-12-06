"""Các mô hình Teacher Open-Vocabulary (Grounding DINO & SAM2)."""

from ovd_distill.teachers.base import (
    BaseTeacher,
    DetectionPrediction,
    MaskPrediction,
)
from ovd_distill.teachers.grounding_dino import GroundingDINOTeacher
from ovd_distill.teachers.sam2 import SAM2Teacher

__all__ = [
    "BaseTeacher",
    "DetectionPrediction",
    "GroundingDINOTeacher",
    "MaskPrediction",
    "SAM2Teacher",
]
