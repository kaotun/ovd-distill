"""Bộ lọc Pseudo-Label, khử trùng lặp NMS và xuất báo cáo kiểm toán chất lượng dữ liệu."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ovd_distill.config import FilterConfig, PromptConfig
from ovd_distill.data.converter import extract_mask_polygons
from ovd_distill.data.label_mapper import LabelMapper


@dataclass
class FilteredInstance:
    """Một đối tượng pseudo-label hợp lệ sau toàn bộ quy trình lọc."""

    class_id: int
    canonical_class: str
    raw_label: str
    bbox_xyxy: list[float]
    dino_score: float
    sam2_iou_score: float
    combined_score: float
    mask_area: int
    polygons_norm: list[list[float]]
    polygons_px: list[list[float]]


@dataclass
class FilteringStats:
    """Thống kê chi tiết số lượng nhãn qua từng cổng kiểm duyệt."""

    total_images: int = 0
    images_with_valid_labels: int = 0
    raw_predictions: int = 0
    rejected_unmapped_label: int = 0
    rejected_low_dino_score: int = 0
    rejected_low_sam2_iou: int = 0
    rejected_invalid_box: int = 0
    rejected_invalid_mask: int = 0
    rejected_empty_polygon: int = 0
    rejected_nms_duplicate: int = 0
    accepted_predictions: int = 0
    class_counts: Counter[str] = field(default_factory=Counter)
    class_score_sums: defaultdict[str, float] = field(default_factory=lambda: defaultdict(float))

    def to_report_rows(self) -> list[dict[str, Any]]:
        return [
            {"stage": "0_raw_predictions", "count": self.raw_predictions},
            {"stage": "1_rejected_unmapped_label", "count": self.rejected_unmapped_label},
            {"stage": "2_rejected_low_dino_score", "count": self.rejected_low_dino_score},
            {"stage": "3_rejected_low_sam2_iou", "count": self.rejected_low_sam2_iou},
            {"stage": "4_rejected_invalid_box", "count": self.rejected_invalid_box},
            {"stage": "5_rejected_invalid_mask", "count": self.rejected_invalid_mask},
            {"stage": "6_rejected_empty_polygon", "count": self.rejected_empty_polygon},
            {"stage": "7_rejected_nms_duplicate", "count": self.rejected_nms_duplicate},
            {"stage": "8_accepted_predictions", "count": self.accepted_predictions},
        ]


def compute_box_iou(box: list[float], boxes: list[list[float]]) -> np.ndarray:
    """Tính IoU giữa 1 box [x1,y1,x2,y2] và danh sách boxes."""
    b = np.asarray(box, dtype=np.float32)
    arr = np.asarray(boxes, dtype=np.float32)
    inter_x1 = np.maximum(b[0], arr[:, 0])
    inter_y1 = np.maximum(b[1], arr[:, 1])
    inter_x2 = np.minimum(b[2], arr[:, 2])
    inter_y2 = np.minimum(b[3], arr[:, 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_b = max(0.0, float((b[2] - b[0]) * (b[3] - b[1])))
    area_arr = np.maximum(0.0, (arr[:, 2] - arr[:, 0]) * (arr[:, 3] - arr[:, 1]))
    union = np.maximum(1e-6, area_b + area_arr - inter_area)
    return inter_area / union


def class_aware_nms(
    instances: list[FilteredInstance],
    iou_threshold: float,
) -> tuple[list[FilteredInstance], int]:
    """Khử trùng lặp theo từng lớp dựa trên `combined_score` và Box IoU."""
    if len(instances) <= 1:
        return instances, 0

    kept: list[FilteredInstance] = []
    by_class: dict[int, list[FilteredInstance]] = defaultdict(list)
    for inst in instances:
        by_class[inst.class_id].append(inst)

    removed_count = 0
    for _, cls_instances in by_class.items():
        ordered = sorted(cls_instances, key=lambda x: x.combined_score, reverse=True)
        while ordered:
            best = ordered.pop(0)
            kept.append(best)
            if not ordered:
                break
            ious = compute_box_iou(best.bbox_xyxy, [o.bbox_xyxy for o in ordered])
            remaining: list[FilteredInstance] = []
            for inst, iou_val in zip(ordered, ious):
                if float(iou_val) >= iou_threshold:
                    removed_count += 1
                else:
                    remaining.append(inst)
            ordered = remaining

    return kept, removed_count


class PseudoLabelFilter:
    """Lọc, chuẩn hóa, khử trùng lặp và thống kê chất lượng pseudo-labels."""

    def __init__(
        self,
        filter_config: FilterConfig,
        prompt_config: PromptConfig,
        min_dino_score: float | None = None,
        min_sam2_iou_score: float | None = None,
    ) -> None:
        self.cfg = filter_config
        self.prompt_cfg = prompt_config
        self.min_dino_score = (
            min_dino_score if min_dino_score is not None else filter_config.min_dino_score
        )
        self.min_sam2_iou_score = (
            min_sam2_iou_score
            if min_sam2_iou_score is not None
            else filter_config.min_sam2_iou_score
        )
        self.mapper = LabelMapper(prompt_config)
        self.stats = FilteringStats()

    @staticmethod
    def clip_box(box: list[float], width: int, height: int) -> list[float]:
        x1, y1, x2, y2 = [float(v) for v in box]
        return [
            max(0.0, min(float(width), x1)),
            max(0.0, min(float(height), y1)),
            max(0.0, min(float(width), x2)),
            max(0.0, min(float(height), y2)),
        ]

    def filter_image(
        self,
        image_width: int,
        image_height: int,
        raw_boxes: list[list[float]],
        raw_scores: list[float],
        raw_labels: list[str],
        masks: list[np.ndarray] | np.ndarray,
        sam2_iou_scores: list[float],
    ) -> list[FilteredInstance]:
        """Lọc toàn bộ dự đoán trên 1 ảnh và cập nhật thống kê."""
        self.stats.total_images += 1
        candidates: list[FilteredInstance] = []

        for idx, (box, dino_score, raw_lbl) in enumerate(zip(raw_boxes, raw_scores, raw_labels)):
            self.stats.raw_predictions += 1

            mapped = self.mapper.map_label(raw_lbl)
            if mapped is None:
                self.stats.rejected_unmapped_label += 1
                continue

            if float(dino_score) < self.min_dino_score:
                self.stats.rejected_low_dino_score += 1
                continue

            iou_score = float(sam2_iou_scores[idx]) if idx < len(sam2_iou_scores) else 0.0
            if iou_score < self.min_sam2_iou_score:
                self.stats.rejected_low_sam2_iou += 1
                continue

            clipped = self.clip_box(box, image_width, image_height)
            bw = clipped[2] - clipped[0]
            bh = clipped[3] - clipped[1]
            if bw <= 0 or bh <= 0 or (bw * bh) < self.cfg.min_box_area:
                self.stats.rejected_invalid_box += 1
                continue

            if idx >= len(masks):
                self.stats.rejected_invalid_mask += 1
                continue
            mask = np.asarray(masks[idx], dtype=bool)
            mask_area = int(mask.sum())
            if mask.ndim != 2 or mask_area < self.cfg.min_mask_area:
                self.stats.rejected_invalid_mask += 1
                continue

            polygons_norm, polygons_px = extract_mask_polygons(
                mask,
                epsilon_ratio=self.cfg.polygon_epsilon_ratio,
                min_area=self.cfg.polygon_min_area,
            )
            if not polygons_norm:
                self.stats.rejected_empty_polygon += 1
                continue

            combined = float(dino_score) * float(iou_score)
            candidates.append(
                FilteredInstance(
                    class_id=mapped.class_id,
                    canonical_class=mapped.canonical_name,
                    raw_label=raw_lbl,
                    bbox_xyxy=clipped,
                    dino_score=float(dino_score),
                    sam2_iou_score=iou_score,
                    combined_score=combined,
                    mask_area=mask_area,
                    polygons_norm=polygons_norm,
                    polygons_px=polygons_px,
                )
            )

        kept, removed_nms = class_aware_nms(candidates, self.cfg.nms_iou_threshold)
        self.stats.rejected_nms_duplicate += removed_nms

        if kept:
            self.stats.images_with_valid_labels += 1
        for inst in kept:
            self.stats.accepted_predictions += 1
            self.stats.class_counts[inst.canonical_class] += 1
            self.stats.class_score_sums[inst.canonical_class] += inst.combined_score

        return kept

    def save_reports(self, reports_dir: str | Path, prefix: str = "") -> dict[str, Path]:
        """Xuất báo cáo lọc (CSV + JSON) để kiểm toán và đối chiếu ablation."""
        out_dir = Path(reports_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        pfx = f"{prefix}_" if prefix else ""

        filtering_csv = out_dir / f"{pfx}filtering_report.csv"
        with filtering_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["stage", "count"])
            writer.writeheader()
            writer.writerows(self.stats.to_report_rows())

        dist_csv = out_dir / f"{pfx}class_distribution.csv"
        with dist_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=["class_id", "canonical_class", "count", "mean_combined_score"]
            )
            writer.writeheader()
            for cid, cls_name in enumerate(self.prompt_cfg.canonical_classes):
                cnt = self.stats.class_counts.get(cls_name, 0)
                mean_score = (
                    round(self.stats.class_score_sums[cls_name] / cnt, 4) if cnt > 0 else 0.0
                )
                writer.writerow(
                    {
                        "class_id": cid,
                        "canonical_class": cls_name,
                        "count": cnt,
                        "mean_combined_score": mean_score,
                    }
                )

        raw = max(1, self.stats.raw_predictions)
        summary = {
            "total_images": self.stats.total_images,
            "images_with_valid_labels": self.stats.images_with_valid_labels,
            "raw_predictions": self.stats.raw_predictions,
            "accepted_predictions": self.stats.accepted_predictions,
            "acceptance_rate": round(self.stats.accepted_predictions / raw, 4),
            "rejection_rate": round(1.0 - (self.stats.accepted_predictions / raw), 4),
            "thresholds": {
                "min_dino_score": self.min_dino_score,
                "min_sam2_iou_score": self.min_sam2_iou_score,
                "nms_iou_threshold": self.cfg.nms_iou_threshold,
            },
            "unmapped_labels": self.mapper.get_unmapped_report(),
            "class_counts": dict(self.stats.class_counts),
        }
        summary_json = out_dir / f"{pfx}pseudo_label_summary.json"
        summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

        return {
            "filtering_report": filtering_csv,
            "class_distribution": dist_csv,
            "summary": summary_json,
        }
