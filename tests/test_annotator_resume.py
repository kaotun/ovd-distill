"""Kiểm thử cơ chế chạy tuần tự Teacher, unload giải phóng VRAM và resume qua manifest.json."""

import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from ovd_distill.config import DatasetConfig, FilterConfig, PipelineConfig, PromptConfig
from ovd_distill.data.annotator import SequentialTeacherAnnotator
from ovd_distill.teachers.base import DetectionPrediction, MaskPrediction


class _FakeDINO:
    loaded = False
    unloaded = False
    calls = 0

    def __init__(self, *args, **kwargs) -> None:
        pass

    def load(self) -> None:
        _FakeDINO.loaded = True

    def predict(self, image, prompts) -> DetectionPrediction:
        _FakeDINO.calls += 1
        w, h = image.size
        return DetectionPrediction(
            boxes=np.array([[10.0, 10.0, 60.0, 60.0]], dtype=np.float32),
            scores=np.array([0.85], dtype=np.float32),
            labels=["car"],
            image_width=w,
            image_height=h,
        )

    def unload(self) -> None:
        _FakeDINO.unloaded = True


class _FakeSAM2:
    loaded = False
    unloaded = False
    calls = 0

    def __init__(self, *args, **kwargs) -> None:
        pass

    def load(self) -> None:
        _FakeSAM2.loaded = True

    def predict(self, image, boxes_xyxy) -> MaskPrediction:
        _FakeSAM2.calls += 1
        w, h = image.size
        mask = np.zeros((1, h, w), dtype=bool)
        mask[0, 10:60, 10:60] = True
        return MaskPrediction(
            masks=mask,
            iou_scores=np.array([0.92], dtype=np.float32),
            boxes=boxes_xyxy,
        )

    def unload(self) -> None:
        _FakeSAM2.unloaded = True


def test_sequential_teacher_and_manifest_resume(tmp_path: Path) -> None:
    _FakeDINO.loaded = _FakeDINO.unloaded = False
    _FakeDINO.calls = 0
    _FakeSAM2.loaded = _FakeSAM2.unloaded = False
    _FakeSAM2.calls = 0

    raw_dir = tmp_path / "raw_images"
    raw_dir.mkdir()
    for i in range(3):
        img = np.zeros((80, 80, 3), dtype=np.uint8)
        cv2.imwrite(str(raw_dir / f"img_{i}.jpg"), img)

    cfg = PipelineConfig(
        dataset=DatasetConfig(
            raw_images_dir=raw_dir,
            teacher_cache_dir=tmp_path / "cache",
            processed_dir=tmp_path / "processed",
            reports_dir=tmp_path / "reports",
        ),
        prompts=PromptConfig(canonical_classes=["car"], prompts=["car"], synonym_map={"car": "car"}),
        filter=FilterConfig(),
    )

    with (
        patch("ovd_distill.data.annotator.GroundingDINOTeacher", _FakeDINO),
        patch("ovd_distill.data.annotator.SAM2Teacher", _FakeSAM2),
    ):
        annotator = SequentialTeacherAnnotator(cfg)
        annotator.run_all(device="cpu")

        assert _FakeDINO.loaded and _FakeDINO.unloaded
        assert _FakeSAM2.loaded and _FakeSAM2.unloaded
        assert _FakeDINO.calls == 3
        assert _FakeSAM2.calls == 3

        manifest = json.loads((tmp_path / "cache" / "manifest.json").read_text(encoding="utf-8"))
        assert len(manifest["dino_done"]) == 3
        assert len(manifest["sam2_done"]) == 3

        # Chạy lại lần 2 -> không gọi lại bất kỳ model nào vì đã có trong manifest
        annotator.run_all(device="cpu")
        assert _FakeDINO.calls == 3
        assert _FakeSAM2.calls == 3
