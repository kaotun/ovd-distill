"""Chạy thực nghiệm Ablation Study cho Confidence-Aware Pseudo-Label Supervision (Phase 5)."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any

from ovd_distill.config import PipelineConfig, SupervisionMode
from ovd_distill.data.dataset_builder import build_student_dataset
from ovd_distill.students.yolo import YOLOStudent
from ovd_distill.utils.device import free_vram

logger = logging.getLogger(__name__)


class ConfidenceSupervisionRunner:
    """So sánh có kiểm soát giữa E0 (Baseline), E1 (Filtered), E2 (Weighted) và E3 (KD + WBF)."""

    def __init__(self, config: PipelineConfig, device: str) -> None:
        self.config = config
        self.device = device

    def run_ablation(
        self,
        modes: tuple[SupervisionMode, ...] = (
            SupervisionMode.BASELINE,
            SupervisionMode.CONFIDENCE_FILTERED,
            SupervisionMode.CONFIDENCE_WEIGHTED,
            SupervisionMode.KD_SELF_TRAIN,
        ),
        skip_existing: bool = True,
    ) -> dict[str, dict[str, Any]]:
        """Chuẩn bị dataset và huấn luyện tuần tự từng thí nghiệm với cùng siêu tham số."""
        results: dict[str, dict[str, Any]] = {}
        checkpoints_dir = self.config.output_dir / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)

        for mode in modes:
            target_ckpt = checkpoints_dir / f"student_{mode.value}.pt"
            if skip_existing and target_ckpt.exists():
                logger.info("=== Bỏ qua %s (đã có checkpoint: %s) ===", mode.value, target_ckpt)
                results[mode.value] = {
                    "mode": mode.value,
                    "data_yaml": str(self.config.dataset.processed_dir / mode.value / "data.yaml"),
                    "checkpoint": str(target_ckpt),
                    "reports": {},
                    "skipped_existing": True,
                }
                continue

            logger.info("=== Chạy thí nghiệm %s ===", mode.value)

            # Nếu chạy E3 (KD + Self-Train), dùng checkpoint tốt nhất vòng 1 (ưu tiên E2 -> E0) cho WBF
            round1_ckpt: Path | None = None
            if mode == SupervisionMode.KD_SELF_TRAIN:
                for cand_mode in (
                    SupervisionMode.CONFIDENCE_WEIGHTED.value,
                    SupervisionMode.BASELINE.value,
                ):
                    cand = checkpoints_dir / f"student_{cand_mode}.pt"
                    if cand.exists():
                        round1_ckpt = cand
                        break

            ds_info = build_student_dataset(
                self.config,
                mode=mode,
                student_round1_ckpt=round1_ckpt,
            )
            student = YOLOStudent(self.config.student, device=self.device)
            use_kd = mode == SupervisionMode.KD_SELF_TRAIN and self.config.kd.enabled
            try:
                best_pt = student.train(
                    data_yaml=ds_info["data_yaml"],
                    project=self.config.output_dir / "train_runs",
                    name=mode.value,
                    use_kd=use_kd,
                    kd_config=self.config.kd if use_kd else None,
                    train_scores_path=ds_info.get("train_image_scores"),
                )

                # Lưu bản sao checkpoint chuẩn hóa tên (student_e0_baseline.pt, student_e1_...)
                target_ckpt = checkpoints_dir / f"student_{mode.value}.pt"
                if best_pt.exists():
                    target_ckpt.write_bytes(best_pt.read_bytes())

                results[mode.value] = {
                    "mode": mode.value,
                    "data_yaml": str(ds_info["data_yaml"]),
                    "checkpoint": str(target_ckpt if target_ckpt.exists() else best_pt),
                    "reports": {k: str(v) for k, v in ds_info["reports"].items()},
                }
            finally:
                student.unload()
                del student
                free_vram()

        summary_csv = self.config.output_dir / "metrics" / "ablation_runs.csv"
        summary_csv.parent.mkdir(parents=True, exist_ok=True)
        with summary_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["mode", "data_yaml", "checkpoint"])
            writer.writeheader()
            for r in results.values():
                writer.writerow(
                    {
                        "mode": r["mode"],
                        "data_yaml": r["data_yaml"],
                        "checkpoint": r["checkpoint"],
                    }
                )
        return results
