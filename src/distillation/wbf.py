"""Weighted Boxes Fusion (WBF) hợp nhất dự đoán giữa Teacher và Student vòng 1 (Self-Training)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np


def _box_iou_xyxy(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float((box_a[2] - box_a[0]) * (box_a[3] - box_a[1])))
    area_b = max(0.0, float((box_b[2] - box_b[0]) * (box_b[3] - box_b[1])))
    return inter / max(1e-6, area_a + area_b - inter)


def weighted_boxes_fusion(
    boxes_list: list[list[list[float]]],
    scores_list: list[list[float]],
    labels_list: list[list[int]],
    weights: list[float] | None = None,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hợp nhất bounding boxes từ nhiều nguồn (ví dụ Teacher + Student) theo WBF.

    Khác với NMS (chỉ giữ 1 box và vứt phần còn lại), WBF tính trung bình có trọng số
    tọa độ các box trùng khớp và tăng điểm tin cậy khi nhiều nguồn cùng đồng thuận.
    """
    num_models = len(boxes_list)
    if weights is None:
        weights = [1.0] * num_models
    if len(weights) != num_models:
        raise ValueError("Độ dài weights phải bằng số lượng model.")

    total_weight = sum(weights)
    if total_weight <= 0:
        raise ValueError("Tổng weights phải > 0.")

    # Gom toàn bộ box theo từng class_id
    by_class: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for model_idx in range(num_models):
        w_m = float(weights[model_idx])
        for box, score, label in zip(
            boxes_list[model_idx], scores_list[model_idx], labels_list[model_idx]
        ):
            sc = float(score)
            if sc < skip_box_thr:
                continue
            by_class[int(label)].append(
                {
                    "box": np.asarray(box, dtype=np.float32),
                    "score": sc,
                    "weighted_score": sc * w_m,
                    "weight": w_m,
                    "model_idx": model_idx,
                }
            )

    out_boxes: list[np.ndarray] = []
    out_scores: list[float] = []
    out_labels: list[int] = []

    for cls_id, items in by_class.items():
        items.sort(key=lambda x: x["weighted_score"], reverse=True)
        clusters: list[dict[str, Any]] = []

        for item in items:
            best_idx = -1
            best_iou = iou_thr
            for c_idx, cluster in enumerate(clusters):
                iou = _box_iou_xyxy(item["box"], cluster["avg_box"])
                if iou >= best_iou:
                    best_iou = iou
                    best_idx = c_idx

            if best_idx == -1:
                clusters.append(
                    {
                        "members": [item],
                        "avg_box": item["box"].copy(),
                        "weight_sum": item["weighted_score"],
                    }
                )
            else:
                cl = clusters[best_idx]
                cl["members"].append(item)
                cl["weight_sum"] += item["weighted_score"]
                # Cập nhật trung bình có trọng số theo (score * model_weight)
                w_boxes = sum(m["box"] * m["weighted_score"] for m in cl["members"])
                cl["avg_box"] = w_boxes / max(1e-6, cl["weight_sum"])

        for cl in clusters:
            # Điểm tin cậy WBF: tổng weighted_score chia cho tổng trọng số toàn bộ mô hình
            fused_score = min(1.0, float(cl["weight_sum"]) / total_weight)
            out_boxes.append(cl["avg_box"])
            out_scores.append(fused_score)
            out_labels.append(cls_id)

    if not out_boxes:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    order = np.argsort(out_scores)[::-1]
    return (
        np.asarray(out_boxes, dtype=np.float32)[order],
        np.asarray(out_scores, dtype=np.float32)[order],
        np.asarray(out_labels, dtype=np.int64)[order],
    )
