"""Kiểm thử nạp cấu hình YAML và validation tỷ lệ chia tập."""

from pathlib import Path

import pytest

from ovd_distill.config import DatasetConfig, PipelineConfig, SupervisionMode, TaskType


def test_load_default_configs_from_yaml() -> None:
    configs_dir = Path(__file__).resolve().parents[1] / "configs"
    cfg = PipelineConfig.from_yaml_dir(configs_dir)

    assert cfg.dataset.train_ratio == pytest.approx(0.70)
    assert cfg.dataset.val_ratio == pytest.approx(0.15)
    assert cfg.dataset.test_ratio == pytest.approx(0.15)
    assert "bus" in cfg.prompts.canonical_classes
    assert len(cfg.prompts.canonical_classes) == 17
    assert cfg.student.task == TaskType.SEGMENT
    assert cfg.student.model == "yolo11m-seg.pt"
    assert cfg.student.imgsz == 640
    assert cfg.dataset.max_images == 12000
    assert cfg.kd.enabled is True
    assert cfg.kd.teacher_backbone == "facebook/dinov2-small"


def test_dataset_split_ratio_validation() -> None:
    with pytest.raises(ValueError, match="Tổng tỷ lệ"):
        DatasetConfig(train_ratio=0.5, val_ratio=0.2, test_ratio=0.2)


def test_supervision_mode_enum() -> None:
    assert SupervisionMode("e0_baseline") == SupervisionMode.BASELINE
    assert SupervisionMode("e1_confidence_filtered") == SupervisionMode.CONFIDENCE_FILTERED
    assert SupervisionMode("e3_kd_self_train") == SupervisionMode.KD_SELF_TRAIN
