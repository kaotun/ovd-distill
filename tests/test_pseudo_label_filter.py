"""Kiểm thử bộ lọc pseudo-label: ngưỡng tin cậy, cắt biên box, mask rỗng và Class-aware NMS."""

from pathlib import Path

import numpy as np

from ovd_distill.config import FilterConfig, PromptConfig
from ovd_distill.data.pseudo_label_filter import PseudoLabelFilter


def _rect_mask(h: int, w: int, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    m[y1:y2, x1:x2] = True
    return m


def test_pseudo_label_filter_rejects_and_deduplicates(tmp_path: Path) -> None:
    filter_cfg = FilterConfig(
        min_dino_score=0.40,
        min_sam2_iou_score=0.70,
        min_box_area=100.0,
        min_mask_area=100,
        nms_iou_threshold=0.50,
    )
    prompt_cfg = PromptConfig(
        canonical_classes=["car", "person"],
        synonym_map={"car": "car", "person": "person"},
    )
    flt = PseudoLabelFilter(filter_cfg, prompt_cfg)

    h, w = 200, 200
    raw_boxes = [
        [-10.0, 10.0, 110.0, 110.0],  # Hợp lệ (sẽ được cắt về x1=0), score cao
        [5.0, 12.0, 108.0, 108.0],    # Trùng lặp với box 0 (cùng lớp car) -> bị NMS loại
        [120.0, 120.0, 180.0, 180.0], # Score DINO thấp (0.20) -> bị loại
        [120.0, 120.0, 180.0, 180.0], # Score SAM2 IoU thấp (0.50) -> bị loại
        [120.0, 120.0, 180.0, 180.0], # Nhãn lạ "spaceship" -> bị loại
        [10.0, 120.0, 70.0, 180.0],   # Hợp lệ (lớp person)
    ]
    raw_scores = [0.90, 0.60, 0.20, 0.85, 0.95, 0.80]
    raw_labels = ["car", "car", "car", "car", "spaceship", "person"]
    masks = [
        _rect_mask(h, w, 0, 10, 110, 110),
        _rect_mask(h, w, 5, 12, 108, 108),
        _rect_mask(h, w, 120, 120, 180, 180),
        _rect_mask(h, w, 120, 120, 180, 180),
        _rect_mask(h, w, 120, 120, 180, 180),
        _rect_mask(h, w, 10, 120, 70, 180),
    ]
    sam2_ious = [0.92, 0.88, 0.90, 0.50, 0.95, 0.85]

    kept = flt.filter_image(w, h, raw_boxes, raw_scores, raw_labels, masks, sam2_ious)

    assert len(kept) == 2
    classes_kept = {inst.canonical_class for inst in kept}
    assert classes_kept == {"car", "person"}

    car_inst = next(inst for inst in kept if inst.canonical_class == "car")
    assert car_inst.bbox_xyxy[0] == 0.0  # Đã cắt biên âm về 0

    assert flt.stats.rejected_unmapped_label == 1
    assert flt.stats.rejected_low_dino_score == 1
    assert flt.stats.rejected_low_sam2_iou == 1
    assert flt.stats.rejected_nms_duplicate == 1

    reports = flt.save_reports(tmp_path)
    assert reports["filtering_report"].exists()
    assert reports["class_distribution"].exists()
    assert reports["summary"].exists()
