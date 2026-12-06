"""OVD-Distill: Chưng cất tri thức Open-Vocabulary Detection & Segmentation tối ưu cho GPU T4."""

from __future__ import annotations

from ovd_distill.config import (
    DatasetConfig,
    FilterConfig,
    PipelineConfig,
    PromptConfig,
    StudentConfig,
    TeacherConfig,
)
from ovd_distill.pipeline import DistillationPipeline

__version__ = "0.2.0"

__all__ = [
    "DatasetConfig",
    "DistillationPipeline",
    "FilterConfig",
    "PipelineConfig",
    "PromptConfig",
    "StudentConfig",
    "TeacherConfig",
]
