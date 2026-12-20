"""Cải tiến chưng cất nhẹ: Confidence-Aware Supervision, WBF Self-Training & Feature-Level KD."""

from src.distillation.confidence_supervision import ConfidenceSupervisionRunner
from src.distillation.kd_trainer import build_kd_segmentation_trainer_class
from src.distillation.wbf import weighted_boxes_fusion

__all__ = [
    "ConfidenceSupervisionRunner",
    "build_kd_segmentation_trainer_class",
    "weighted_boxes_fusion",
]
