"""Xây dựng bộ dữ liệu YOLO + COCO không rò rỉ (train/val/test) và vẽ ảnh kiểm tra nhãn."""

from __future__ import annotations

import json
import logging
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import yaml

from ovd_distill.config import PipelineConfig, SupervisionMode
from ovd_distill.data.annotator import collect_images
from ovd_distill.data.coco_exporter import COCOExporter
from ovd_distill.data.converter import polygons_to_yolo_lines, rle_to_mask
from ovd_distill.data.pseudo_label_filter import FilteredInstance, PseudoLabelFilter

logger = logging.getLogger(__name__)


def split_images_no_leakage(
    image_paths: list[Path],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    group_fn: Callable[[Path], str] | None = None,
) -> dict[str, list[Path]]:
    """Chia tập train/val/test theo nhóm (group_id) để không rò rỉ khung hình liên quan."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Tổng tỷ lệ train/val/test phải bằng 1.0")
    if len(image_paths) < 3:
        raise ValueError(f"Cần tối thiểu 3 ảnh để chia 3 tập, hiện có {len(image_paths)} ảnh.")

    groups: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(image_paths):
        gid = group_fn(p) if group_fn is not None else p.stem
        groups[gid].append(p)

    group_keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    n = len(group_keys)
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1

    train_keys = group_keys[:n_train]
    val_keys = group_keys[n_train : n_train + n_val]
    test_keys = group_keys[n_train + n_val :]

    splits: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    for k in train_keys:
        splits["train"].extend(groups[k])
    for k in val_keys:
        splits["val"].extend(groups[k])
    for k in test_keys:
        splits["test"].extend(groups[k])

    return splits


def render_label_previews(
    image_label_pairs: list[tuple[Path, list[FilteredInstance]]],
    out_dir: str | Path,
    max_samples: int = 12,
) -> list[Path]:
    """Vẽ polygon & nhãn lớp đè lên ảnh gốc để kiểm tra trực quan (Phase 3 Exit Criteria)."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    palette = [
        (59, 130, 246),
        (34, 197, 94),
        (239, 68, 68),
        (249, 115, 22),
        (168, 85, 247),
        (20, 184, 166),
        (234, 179, 8),
        (236, 72, 153),
    ]

    for img_path, instances in image_label_pairs[:max_samples]:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        overlay = img.copy()

        for inst in instances:
            color = palette[inst.class_id % len(palette)]
            for poly in inst.polygons_px:
                pts = np.asarray(poly, dtype=np.int32).reshape(-1, 2)
                cv2.fillPoly(overlay, [pts], color)
                cv2.polylines(img, [pts], isClosed=True, color=color, thickness=2)

            x1, y1, _, _ = [int(v) for v in inst.bbox_xyxy]
            label_txt = f"{inst.canonical_class} ({inst.combined_score:.2f})"
            cv2.putText(
                img,
                label_txt,
                (max(0, x1), max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
                cv2.LINE_AA,
            )

        blended = cv2.addWeighted(overlay, 0.30, img, 0.70, 0)
        preview_file = out_path / f"preview_{img_path.stem}.jpg"
        cv2.imwrite(str(preview_file), blended)
        saved.append(preview_file)

    return saved


def _link_or_copy_image(src: Path, dst: Path) -> None:
    """Liên kết tượng trưng (symlink) tới ảnh nguồn để không tốn đĩa & copy 60k ảnh; fallback copy2 nếu OS chặn."""
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, dst)


def _precompute_student_wbf_predictions(
    image_paths: list[Path],
    student_model: Any,
    imgsz: int,
    batch_size: int = 8,
) -> dict[str, tuple[list[list[float]], list[float], list[int], tuple[int, int], list[Any] | None]]:
    """Chạy YOLO Student theo từng micro-batch (len(source) <= cur_batch, tự hạ batch khi OOM) cho WBF Self-Training.

    Lưu ý: Ultralytics có thể gom toàn bộ danh sách `source` vào cùng một batch warmup/inference,
    nên kích thước lát cắt `sources` phải bị giới hạn trực tiếp bởi `cur_batch` (<= 8) thay vì 256.
    """
    from ovd_distill.utils.device import free_vram

    preds: dict[str, tuple[list[list[float]], list[float], list[int], tuple[int, int], list[Any] | None]] = {}
    cur_batch = max(1, batch_size)
    start = 0
    while start < len(image_paths):
        chunk = image_paths[start : start + cur_batch]
        sources = [str(p) for p in chunk]
        try:
            results = student_model.predict(
                source=sources,
                imgsz=imgsz,
                conf=0.25,
                batch=len(sources),
                stream=True,
                verbose=False,
            )
            chunk_preds: dict[str, tuple[list[list[float]], list[float], list[int], tuple[int, int], list[Any] | None]] = {}
            for img_path, res in zip(chunk, results):
                if res.boxes is None or len(res.boxes) == 0:
                    chunk_preds[img_path.name] = ([], [], [], tuple(res.orig_shape), None)
                    continue
                s_boxes = res.boxes.xyxy.cpu().numpy().tolist()
                s_scores = res.boxes.conf.cpu().numpy().tolist()
                s_cids = res.boxes.cls.cpu().numpy().astype(int).tolist()
                masks_xy = [np.asarray(m, dtype=np.float32) for m in res.masks.xy] if res.masks is not None else None
                chunk_preds[img_path.name] = (s_boxes, s_scores, s_cids, tuple(res.orig_shape), masks_xy)
            preds.update(chunk_preds)
            start += len(chunk)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and cur_batch > 1:
                cur_batch = max(1, cur_batch // 2)
                logger.warning("WBF predict gặp OOM! Giải phóng VRAM và thử lại với batch=%d.", cur_batch)
                if hasattr(student_model, "predictor"):
                    student_model.predictor = None
                free_vram()
                continue
            raise
    return preds


def _augment_train_with_student_wbf(
    img_path: Path,
    teacher_instances: list[FilteredInstance],
    student_model: Any,
    class_names: list[str],
    imgsz: int,
    wbf_iou_thr: float,
    student_conf_thr: float,
    precomputed_pred: tuple[list[list[float]], list[float], list[int], tuple[int, int], list[Any] | None] | None = None,
    min_area: int = 100,
) -> list[FilteredInstance]:
    """Hợp nhất dự đoán Teacher và Student vòng 1 bằng WBF để bù các đối tượng Teacher bỏ sót."""
    from ovd_distill.data.pseudo_label_filter import compute_box_iou
    from ovd_distill.distillation.wbf import weighted_boxes_fusion

    if precomputed_pred is not None:
        s_boxes, s_scores, s_cids, orig_shape, masks_xy = precomputed_pred
        orig_h, orig_w = orig_shape
    else:
        res = student_model.predict(source=str(img_path), imgsz=imgsz, conf=0.25, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return teacher_instances
        s_boxes = res.boxes.xyxy.cpu().numpy().tolist()
        s_scores = res.boxes.conf.cpu().numpy().tolist()
        s_cids = res.boxes.cls.cpu().numpy().astype(int).tolist()
        orig_h, orig_w = res.orig_shape
        masks_xy = res.masks.xy if res.masks is not None else None

    if not s_boxes:
        return teacher_instances

    t_boxes = [inst.bbox_xyxy for inst in teacher_instances]
    t_scores = [inst.combined_score for inst in teacher_instances]
    t_cids = [inst.class_id for inst in teacher_instances]

    fused_boxes, fused_scores, fused_cids = weighted_boxes_fusion(
        [t_boxes, s_boxes],
        [t_scores, s_scores],
        [t_cids, s_cids],
        weights=[1.0, 0.65],
        iou_thr=wbf_iou_thr,
    )

    updated = list(teacher_instances)
    # 1. Cập nhật điểm tin cậy cho các đối tượng Teacher đã có đồng thuận từ Student
    for inst in updated:
        if len(fused_boxes) > 0:
            ious = compute_box_iou(inst.bbox_xyxy, fused_boxes.tolist())
            best_idx = int(np.argmax(ious))
            if float(ious[best_idx]) >= 0.50 and int(fused_cids[best_idx]) == inst.class_id:
                inst.combined_score = float(max(inst.combined_score, fused_scores[best_idx]))

    # 2. Bổ sung các đối tượng mới mà Student vòng 1 tự tin cao (>= student_conf_thr) nhưng Teacher bỏ sót
    for i, (sb, sc, scid) in enumerate(zip(s_boxes, s_scores, s_cids)):
        if float(sc) < student_conf_thr or scid >= len(class_names):
            continue
        if t_boxes:
            same_cls_t = [inst.bbox_xyxy for inst in teacher_instances if inst.class_id == scid]
            if same_cls_t and float(np.max(compute_box_iou(sb, same_cls_t))) >= 0.40:
                continue
        if masks_xy is None or i >= len(masks_xy) or len(masks_xy[i]) < 3:
            continue

        pts = np.asarray(masks_xy[i], dtype=np.float64).reshape(-1, 2)
        px_poly = [round(float(v), 2) for v in pts.ravel()]
        norm_pts = pts.copy()
        norm_pts[:, 0] = np.clip(norm_pts[:, 0] / max(1, orig_w), 0.0, 1.0)
        norm_pts[:, 1] = np.clip(norm_pts[:, 1] / max(1, orig_h), 0.0, 1.0)
        norm_poly = [round(float(v), 6) for v in norm_pts.ravel()]

        area = int(cv2.contourArea(pts.astype(np.int32)))
        if area < min_area:
            continue

        updated.append(
            FilteredInstance(
                class_id=scid,
                canonical_class=class_names[scid],
                raw_label=class_names[scid],
                bbox_xyxy=[float(v) for v in sb],
                dino_score=float(sc),
                sam2_iou_score=1.0,
                combined_score=float(sc) * 0.85,
                mask_area=area,
                polygons_norm=[norm_poly],
                polygons_px=[px_poly],
            )
        )

    return updated


def build_student_dataset(
    config: PipelineConfig,
    mode: SupervisionMode = SupervisionMode.BASELINE,
    group_fn: Callable[[Path], str] | None = None,
    save_previews: bool = True,
    student_round1_ckpt: str | Path | None = None,
) -> dict[str, Any]:
    """Lọc cache Teacher và xuất bộ dữ liệu hoàn chỉnh cho YOLO Student + COCOeval."""
    image_paths = collect_images(
        config.dataset.raw_images_dir, max_images=config.dataset.max_images
    )
    if (
        config.dataset.test_images_dir is not None
        and config.dataset.test_images_dir.exists()
        and config.dataset.test_images_dir.resolve() != config.dataset.raw_images_dir.resolve()
    ):
        # Cấp 1: Tách riêng tập Train/Val (85/15 từ train2017) và Test chuẩn (val2017)
        tv_splits = split_images_no_leakage(
            image_paths,
            train_ratio=0.85,
            val_ratio=0.149,
            test_ratio=0.001,
            seed=config.dataset.seed,
            group_fn=group_fn,
        )
        test_paths = collect_images(
            config.dataset.test_images_dir, max_images=config.dataset.max_test_images
        )
        splits = {
            "train": tv_splits["train"],
            "val": tv_splits["val"] + tv_splits["test"],
            "test": test_paths,
        }
    else:
        splits = split_images_no_leakage(
            image_paths,
            train_ratio=config.dataset.train_ratio,
            val_ratio=config.dataset.val_ratio,
            test_ratio=config.dataset.test_ratio,
            seed=config.dataset.seed,
            group_fn=group_fn,
        )

    student_wbf_preds: dict[str, Any] = {}
    if (
        mode == SupervisionMode.KD_SELF_TRAIN
        and config.kd.use_wbf_self_train
        and student_round1_ckpt is not None
        and Path(student_round1_ckpt).exists()
    ):
        from ultralytics import YOLO
        from ovd_distill.utils.device import free_vram

        free_vram()
        logger.info("Đang nạp Student vòng 1 (%s) cho WBF Self-Training theo batch...", student_round1_ckpt)
        round1_yolo = YOLO(str(student_round1_ckpt))
        student_wbf_preds = _precompute_student_wbf_predictions(
            image_paths=splits["train"],
            student_model=round1_yolo,
            imgsz=config.student.imgsz,
            batch_size=min(8, max(4, config.student.batch)),
        )
        if hasattr(round1_yolo, "predictor"):
            round1_yolo.predictor = None
        del round1_yolo
        free_vram()

    if mode == SupervisionMode.CONFIDENCE_FILTERED:
        min_dino = config.filter.strict_min_dino_score
        min_sam2 = config.filter.strict_min_sam2_iou_score
    else:
        min_dino = config.filter.min_dino_score
        min_sam2 = config.filter.min_sam2_iou_score

    label_filter = PseudoLabelFilter(
        filter_config=config.filter,
        prompt_config=config.prompts,
        min_dino_score=min_dino,
        min_sam2_iou_score=min_sam2,
    )

    sam2_dir = config.dataset.teacher_cache_dir / "sam2"
    dataset_root = config.dataset.processed_dir / mode.value
    if dataset_root.exists():
        shutil.rmtree(dataset_root)
    dataset_root.mkdir(parents=True, exist_ok=True)

    preview_candidates: list[tuple[Path, list[FilteredInstance]]] = []
    image_mean_scores: dict[Path, float] = {}
    train_pos_imgs: list[Path] = []
    train_empty_imgs: list[Path] = []
    coco_paths: dict[str, Path] = {}
    teacher_test_preds: list[dict[str, Any]] = []
    test_image_id_map: dict[str, int] = {}

    global_img_id = 1
    for split_name, split_paths in splits.items():
        img_out = dataset_root / split_name / "images"
        lbl_out = dataset_root / split_name / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        coco_exporter = COCOExporter(config.prompts.canonical_classes)

        for img_path in split_paths:
            copied_img = img_out / img_path.name
            _link_or_copy_image(img_path, copied_img)
            cache_file = sam2_dir / f"{img_path.stem}.json"

            instances: list[FilteredInstance] = []
            if cache_file.exists():
                rec = json.loads(cache_file.read_text(encoding="utf-8"))
                masks = [rle_to_mask(rle) for rle in rec.get("masks_rle", [])]
                instances = label_filter.filter_image(
                    image_width=int(rec["width"]),
                    image_height=int(rec["height"]),
                    raw_boxes=rec.get("boxes", []),
                    raw_scores=rec.get("dino_scores", []),
                    raw_labels=rec.get("labels", []),
                    masks=masks,
                    sam2_iou_scores=rec.get("sam2_iou_scores", []),
                )
                img_w, img_h = int(rec["width"]), int(rec["height"])
            else:
                img_arr = cv2.imread(str(img_path))
                img_h, img_w = img_arr.shape[:2] if img_arr is not None else (0, 0)

            if split_name == "train" and img_path.name in student_wbf_preds:
                instances = _augment_train_with_student_wbf(
                    img_path=img_path,
                    teacher_instances=instances,
                    student_model=None,
                    class_names=config.prompts.canonical_classes,
                    imgsz=config.student.imgsz,
                    wbf_iou_thr=config.kd.wbf_iou_thr,
                    student_conf_thr=config.kd.student_conf_thr,
                    precomputed_pred=student_wbf_preds[img_path.name],
                    min_area=config.filter.polygon_min_area,
                )

            yolo_lines: list[str] = []
            coco_instances: list[dict[str, Any]] = []
            for inst in instances:
                yolo_lines.extend(polygons_to_yolo_lines(inst.class_id, inst.polygons_norm))
                coco_instances.append(
                    {
                        "class_id": inst.class_id,
                        "bbox_xyxy": inst.bbox_xyxy,
                        "polygons_px": inst.polygons_px,
                        "area": inst.mask_area,
                        "teacher_score": inst.combined_score,
                    }
                )
                if split_name == "test":
                    x1, y1, x2, y2 = inst.bbox_xyxy
                    teacher_test_preds.append(
                        {
                            "image_id": global_img_id,
                            "category_id": inst.class_id,
                            "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                            "score": round(inst.combined_score, 4),
                            "segmentation": inst.polygons_px,
                        }
                    )

            (lbl_out / f"{img_path.stem}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")
            coco_exporter.add_image(
                image_id=global_img_id,
                file_name=img_path.name,
                width=img_w,
                height=img_h,
                instances=coco_instances,
            )
            if split_name == "test":
                test_image_id_map[img_path.name] = global_img_id

            if split_name == "train":
                if instances:
                    train_pos_imgs.append(copied_img)
                    image_mean_scores[copied_img] = float(
                        np.mean([inst.combined_score for inst in instances])
                    )
                    if len(preview_candidates) < 12:
                        preview_candidates.append((img_path, instances))
                else:
                    train_empty_imgs.append(copied_img)

            global_img_id += 1

        coco_file = dataset_root / "coco" / f"annotations_{split_name}.json"
        coco_exporter.save(coco_file)
        coco_paths[split_name] = coco_file

    # Cấp 1: Giảm nhiễu âm tính giả (False Negative poisoning) bằng cách giới hạn ảnh rỗng nhãn trong train
    if (
        config.dataset.max_empty_train_ratio is not None
        and len(train_pos_imgs) > 0
        and len(train_empty_imgs) > 0
    ):
        max_empty = int(round(len(train_pos_imgs) * config.dataset.max_empty_train_ratio))
        if len(train_empty_imgs) > max_empty:
            rng = random.Random(config.dataset.seed)
            shuffled_empty = list(train_empty_imgs)
            rng.shuffle(shuffled_empty)
            for drop_img in shuffled_empty[max_empty:]:
                drop_lbl = dataset_root / "train" / "labels" / f"{drop_img.stem}.txt"
                drop_img.unlink(missing_ok=True)
                drop_lbl.unlink(missing_ok=True)

    scores_json_path = dataset_root / "train_image_scores.json"
    scores_json_path.write_text(
        json.dumps({os.path.abspath(k): round(v, 4) for k, v in image_mean_scores.items()}, indent=2),
        encoding="utf-8",
    )

    # Chế độ E2: Confidence-weighted sample selection (oversample ảnh có confidence cao trên tập train)
    # E3 đã có batch confidence weighting trong KDSegmentationTrainer nên giữ 1.0x epoch để tránh kéo dài +50% thời gian.
    train_entry: str = "train/images"
    if mode == SupervisionMode.CONFIDENCE_WEIGHTED and image_mean_scores:
        scores_vals = list(image_mean_scores.values())
        median_score = float(np.median(scores_vals))
        weighted_list: list[str] = []
        for p in sorted((dataset_root / "train" / "images").iterdir()):
            abs_path = os.path.abspath(p)
            weighted_list.append(abs_path)
            if image_mean_scores.get(p, 0.0) >= median_score:
                weighted_list.append(abs_path)
        train_txt = dataset_root / "train_weighted.txt"
        train_txt.write_text("\n".join(weighted_list), encoding="utf-8")
        train_entry = "train_weighted.txt"

    data_yaml_dict = {
        "path": os.path.abspath(dataset_root),
        "train": train_entry,
        "val": "val/images",
        "test": "test/images",
        "names": {i: name for i, name in enumerate(config.prompts.canonical_classes)},
    }
    data_yaml_path = dataset_root / "data.yaml"
    data_yaml_path.write_text(
        yaml.safe_dump(data_yaml_dict, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    teacher_preds_path = dataset_root / "coco" / "teacher_test_predictions.json"
    teacher_preds_path.write_text(
        json.dumps(teacher_test_preds, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (dataset_root / "coco" / "test_image_id_map.json").write_text(
        json.dumps(test_image_id_map, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    report_paths = label_filter.save_reports(config.dataset.reports_dir, prefix=mode.value)
    preview_paths: list[Path] = []
    if save_previews and preview_candidates:
        preview_paths = render_label_previews(
            preview_candidates, config.output_dir / "figures" / f"previews_{mode.value}"
        )

    return {
        "mode": mode.value,
        "dataset_root": dataset_root,
        "data_yaml": data_yaml_path,
        "train_image_scores": scores_json_path,
        "coco_annotations": coco_paths,
        "teacher_test_predictions": teacher_preds_path,
        "reports": report_paths,
        "previews": preview_paths,
    }
