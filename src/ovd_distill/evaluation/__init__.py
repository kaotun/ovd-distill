"""Đánh giá chuẩn COCOeval, profiling tốc độ/VRAM/kích thước và trực quan hóa kết quả."""

from ovd_distill.evaluation.coco_metrics import (
    build_aligned_coco_gt_for_test,
    collect_yolo_coco_predictions,
    evaluate_coco_predictions,
    evaluate_per_class_coco,
    save_per_class_metrics_csv,
)
from ovd_distill.evaluation.domain_gt import (
    build_aligned_domain_gt_for_test,
    evaluate_zero_shot_coco_yolo_baseline,
)
from ovd_distill.evaluation.profiler import (
    ModelProfile,
    profile_teacher_pipeline,
    profile_yolo_student,
    save_comparison_table,
)
from ovd_distill.evaluation.visualizer import render_comparison_grid

__all__ = [
    "ModelProfile",
    "build_aligned_coco_gt_for_test",
    "build_aligned_domain_gt_for_test",
    "collect_yolo_coco_predictions",
    "evaluate_coco_predictions",
    "evaluate_per_class_coco",
    "evaluate_zero_shot_coco_yolo_baseline",
    "profile_teacher_pipeline",
    "profile_yolo_student",
    "render_comparison_grid",
    "save_comparison_table",
    "save_per_class_metrics_csv",
]
