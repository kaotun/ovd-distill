"""Orchestrator chính điều phối toàn bộ pipeline chưng cất tri thức trên T4."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from ovd_distill.config import PipelineConfig, SupervisionMode
from ovd_distill.data.annotator import SequentialTeacherAnnotator
from ovd_distill.data.dataset_builder import build_student_dataset
from ovd_distill.distillation.confidence_supervision import ConfidenceSupervisionRunner
from ovd_distill.evaluation.coco_metrics import (
    build_aligned_coco_gt_for_test,
    collect_yolo_coco_predictions,
    evaluate_coco_predictions,
    evaluate_per_class_coco,
)
from ovd_distill.students.yolo import YOLOStudent
from ovd_distill.utils.device import resolve_device
from ovd_distill.utils.reproducibility import get_environment_info, set_seed

logger = logging.getLogger(__name__)


class DistillationPipeline:
    """Điều phối End-to-End từ Open-Vocabulary Teacher sang Fixed-Class Student."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.device = resolve_device(config.device)
        self.config.device = self.device
        self.config.teacher.device = self.device
        set_seed(self.config.seed)

    def annotate_only(self) -> Path:
        """Phase 1: Chạy Grounding DINO -> unload -> SAM2 -> unload kèm manifest resume."""
        annotator = SequentialTeacherAnnotator(self.config)
        return annotator.run_all(device=self.device)

    def prepare_dataset(
        self, mode: SupervisionMode = SupervisionMode.BASELINE
    ) -> dict[str, Any]:
        """Phase 2 & 3: Lọc pseudo-label, ánh xạ taxonomy và xuất YOLO + COCO dataset."""
        return build_student_dataset(self.config, mode=mode)

    def train_only(
        self,
        data_yaml: str | Path,
        run_name: str = "baseline",
    ) -> Path:
        """Phase 4: Huấn luyện Student YOLOv8n-seg và trả về checkpoint best.pt."""
        student = YOLOStudent(self.config.student, device=self.device)
        return student.train(
            data_yaml=data_yaml,
            project=self.config.output_dir / "train_runs",
            name=run_name,
        )

    def run_ablation(
        self,
        modes: tuple[SupervisionMode, ...] = (
            SupervisionMode.BASELINE,
            SupervisionMode.CONFIDENCE_FILTERED,
        ),
    ) -> dict[str, dict[str, Any]]:
        """Phase 5: Thực nghiệm đối chứng E0 (Baseline) vs E1 (Confidence-filtered)."""
        runner = ConfidenceSupervisionRunner(self.config, device=self.device)
        return runner.run_ablation(modes=modes)

    def evaluate_checkpoint(
        self,
        checkpoint_path: str | Path,
        dataset_info: dict[str, Any],
        gt_json_override: str | Path | None = None,
        align_raw_gt: bool = True,
        include_per_class: bool = False,
        eval_segm: bool = True,
    ) -> dict[str, Any]:
        """Phase 6: Đánh giá thống nhất bằng pycocotools trên tập test."""
        dataset_root = Path(dataset_info["dataset_root"])
        test_images_dir = dataset_root / "test" / "images"
        coco_dir = dataset_root / "coco"
        image_id_map = json.loads((coco_dir / "test_image_id_map.json").read_text(encoding="utf-8"))

        if gt_json_override is not None:
            gt_path = Path(gt_json_override)
            if align_raw_gt:
                gt_json = build_aligned_coco_gt_for_test(
                    raw_gt_json_path=gt_path,
                    test_image_id_map=image_id_map,
                    canonical_classes=self.config.prompts.canonical_classes,
                    out_path=coco_dir / "aligned_human_gt_test.json",
                )
            else:
                gt_json = gt_path
        else:
            gt_json = Path(dataset_info["coco_annotations"]["test"])

        student_preds = collect_yolo_coco_predictions(
            checkpoint_path=checkpoint_path,
            test_images_dir=test_images_dir,
            image_id_map=image_id_map,
            imgsz=self.config.student.imgsz,
            device=self.device,
        )
        box_metrics = evaluate_coco_predictions(gt_json, student_preds, iou_type="bbox")
        out: dict[str, Any] = {"bbox": box_metrics}
        if eval_segm:
            out["segm"] = evaluate_coco_predictions(gt_json, student_preds, iou_type="segm")
        if include_per_class:
            out["per_class_bbox"] = evaluate_per_class_coco(gt_json, student_preds, iou_type="bbox")
            if eval_segm:
                out["per_class_segm"] = evaluate_per_class_coco(gt_json, student_preds, iou_type="segm")
        return out

    def run(self, skip_annotation: bool = False) -> dict[str, Any]:
        """Chạy toàn bộ pipeline chuẩn: Save config -> Annotate -> Filter/Export -> Train -> Export ONNX."""
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self.config.save_snapshot(self.config.output_dir / "run_config_snapshot.yaml")
        (self.config.output_dir / "environment_info.json").write_text(
            json.dumps(get_environment_info(), indent=2), encoding="utf-8"
        )

        if not skip_annotation:
            self.annotate_only()

        ds_info = self.prepare_dataset(mode=SupervisionMode.BASELINE)
        best_pt = self.train_only(ds_info["data_yaml"], run_name="e0_baseline")

        student = YOLOStudent(self.config.student, device=self.device)
        student.load(best_pt)
        exported: dict[str, str] = {}
        for fmt in self.config.student.export_formats:
            exported[fmt] = str(student.export(fmt=fmt))

        eval_metrics = self.evaluate_checkpoint(
            best_pt,
            ds_info,
            gt_json_override=self.config.dataset.ground_truth_json,
        )
        return {
            "best_checkpoint": str(best_pt),
            "exported": exported,
            "data_yaml": str(ds_info["data_yaml"]),
            "eval_metrics": eval_metrics,
        }
