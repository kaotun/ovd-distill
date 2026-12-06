"""Đánh giá thống nhất bằng pycocotools (COCOeval) cho cả Teacher và Student."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _mask_to_coco_rle(mask: np.ndarray) -> dict[str, Any]:
    from pycocotools import mask as mask_utils

    fortran_mask = np.asfortranarray(mask.astype(np.uint8))
    rle = mask_utils.encode(fortran_mask)
    rle["counts"] = rle["counts"].decode("utf-8")
    return rle


def build_aligned_coco_gt_for_test(
    raw_gt_json_path: str | Path,
    test_image_id_map: dict[str, int],
    canonical_classes: list[str],
    out_path: str | Path,
) -> Path:
    """Chuẩn hóa file Human Ground Truth COCO về đúng tập ảnh test và category_id (0..N-1)."""
    raw = json.loads(Path(raw_gt_json_path).read_text(encoding="utf-8"))
    canon_to_id = {name.strip().lower(): idx for idx, name in enumerate(canonical_classes)}

    raw_cat_to_canon: dict[int, int] = {}
    for cat in raw.get("categories", []):
        cname = str(cat.get("name", "")).strip().lower()
        if cname in canon_to_id:
            raw_cat_to_canon[int(cat["id"])] = canon_to_id[cname]

    raw_img_to_aligned: dict[int, int] = {}
    aligned_images: list[dict[str, Any]] = []
    for img in raw.get("images", []):
        fname = Path(str(img.get("file_name", ""))).name
        if fname in test_image_id_map:
            new_id = int(test_image_id_map[fname])
            raw_img_to_aligned[int(img["id"])] = new_id
            aligned_images.append(
                {
                    "id": new_id,
                    "file_name": fname,
                    "width": int(img["width"]),
                    "height": int(img["height"]),
                }
            )

    aligned_anns: list[dict[str, Any]] = []
    ann_id = 1
    for ann in raw.get("annotations", []):
        orig_img_id = int(ann["image_id"])
        orig_cat_id = int(ann["category_id"])
        if orig_img_id not in raw_img_to_aligned or orig_cat_id not in raw_cat_to_canon:
            continue
        new_ann = dict(ann)
        new_ann["id"] = ann_id
        new_ann["image_id"] = raw_img_to_aligned[orig_img_id]
        new_ann["category_id"] = raw_cat_to_canon[orig_cat_id]
        aligned_anns.append(new_ann)
        ann_id += 1

    aligned_coco = {
        "images": aligned_images,
        "annotations": aligned_anns,
        "categories": [{"id": i, "name": name} for i, name in enumerate(canonical_classes)],
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(aligned_coco, indent=2), encoding="utf-8")
    return out


def _append_result_to_coco_preds(
    res: Any,
    img_id: int,
    predictions: list[dict[str, Any]],
) -> None:
    if res.boxes is None or len(res.boxes) == 0:
        return
    boxes_xyxy = res.boxes.xyxy.cpu().numpy()
    scores = res.boxes.conf.cpu().numpy()
    cls_ids = res.boxes.cls.cpu().numpy().astype(int)

    orig_h, orig_w = res.orig_shape
    masks_xy = res.masks.xy if res.masks is not None else None
    masks_data = res.masks.data.cpu().numpy() if res.masks is not None else None

    for i in range(len(boxes_xyxy)):
        x1, y1, x2, y2 = [float(v) for v in boxes_xyxy[i]]
        pred_item: dict[str, Any] = {
            "image_id": int(img_id),
            "category_id": int(cls_ids[i]),
            "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
            "score": round(float(scores[i]), 4),
        }
        if masks_xy is not None and i < len(masks_xy) and len(masks_xy[i]) >= 3:
            # Dùng res.masks.xy đã tự động loại bỏ letterbox padding về đúng (orig_h, orig_w)
            binary_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
            pts = np.asarray(masks_xy[i], dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(binary_mask, [pts], 1)
            pred_item["segmentation"] = _mask_to_coco_rle(binary_mask > 0)
        elif masks_data is not None and i < len(masks_data):
            mask_resized = cv2.resize(
                masks_data[i].astype(np.float32),
                (orig_w, orig_h),
                interpolation=cv2.INTER_NEAREST,
            )
            pred_item["segmentation"] = _mask_to_coco_rle(mask_resized > 0.5)
        predictions.append(pred_item)


def collect_yolo_coco_predictions(
    checkpoint_path: str | Path,
    test_images_dir: str | Path,
    image_id_map: dict[str, int],
    imgsz: int = 512,
    conf: float = 0.25,
    device: str = "auto",
) -> list[dict[str, Any]]:
    """Chạy YOLO Student (.pt, .engine hoặc .onnx) trên tập test và thu thập dự đoán chuẩn COCO."""
    from ultralytics import YOLO
    from ovd_distill.utils.device import free_vram

    ckpt = Path(checkpoint_path)
    is_exported = ckpt.suffix.lower() in {".onnx", ".engine"}
    model = YOLO(str(ckpt), task="segment") if is_exported else YOLO(str(ckpt))
    img_dir = Path(test_images_dir)
    predictions: list[dict[str, Any]] = []

    valid_items = [
        (img_dir / img_name, int(img_id))
        for img_name, img_id in sorted(image_id_map.items())
        if (img_dir / img_name).exists()
    ]

    # File .engine / .onnx xuất với batch tĩnh = 1 -> luôn suy luận từng ảnh; file .pt chạy micro-batch 8 ảnh để nhanh gấp ~4x
    step = 1 if is_exported else 8
    try:
        for start in range(0, len(valid_items), step):
            chunk = valid_items[start : start + step]
            if len(chunk) == 1:
                p, iid = chunk[0]
                res_list = model.predict(
                    source=str(p), imgsz=imgsz, conf=conf, device=device, verbose=False
                )
                if res_list:
                    _append_result_to_coco_preds(res_list[0], iid, predictions)
            else:
                sources = [str(p) for p, _ in chunk]
                stream = model.predict(
                    source=sources,
                    imgsz=imgsz,
                    conf=conf,
                    batch=len(sources),
                    device=device,
                    stream=True,
                    verbose=False,
                )
                for (_, iid), res in zip(chunk, stream):
                    _append_result_to_coco_preds(res, iid, predictions)
    finally:
        del model
        free_vram()

    return predictions


def evaluate_coco_predictions(
    gt_json_path: str | Path,
    predictions: list[dict[str, Any]] | str | Path,
    iou_type: str = "bbox",
) -> dict[str, float]:
    """Chấm điểm COCOeval (`AP`, `AP50`, `AP75`, `AR100`) từ file GT và predictions."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if not isinstance(predictions, list):
        pred_list = json.loads(Path(predictions).read_text(encoding="utf-8"))
    else:
        pred_list = predictions

    if not pred_list:
        logger.warning("Danh sách dự đoán rỗng cho iou_type=%s", iou_type)
        return {
            "mAP50_95": 0.0,
            "mAP50": 0.0,
            "mAP75": 0.0,
            "AP_small": 0.0,
            "AP_medium": 0.0,
            "AP_large": 0.0,
            "AR100": 0.0,
        }

    coco_gt = COCO(str(gt_json_path))
    coco_dt = coco_gt.loadRes(pred_list)
    coco_eval = COCOeval(coco_gt, coco_dt, iouType=iou_type)
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    stats = coco_eval.stats
    return {
        "mAP50_95": round(float(stats[0]), 4),
        "mAP50": round(float(stats[1]), 4),
        "mAP75": round(float(stats[2]), 4),
        "AP_small": round(float(stats[3]), 4),
        "AP_medium": round(float(stats[4]), 4),
        "AP_large": round(float(stats[5]), 4),
        "AR100": round(float(stats[8]), 4),
    }


def evaluate_per_class_coco(
    gt_json_path: str | Path,
    predictions: list[dict[str, Any]] | str | Path,
    iou_type: str = "bbox",
) -> list[dict[str, Any]]:
    """Tính AP50 và AP50-95 riêng cho từng lớp (Per-Class Error Analysis) kèm số lượng mẫu GT."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    pred_list = (
        json.loads(Path(predictions).read_text(encoding="utf-8"))
        if not isinstance(predictions, list)
        else predictions
    )
    coco_gt = COCO(str(gt_json_path))
    cat_ids = coco_gt.getCatIds()
    cats = coco_gt.loadCats(cat_ids)

    if not pred_list:
        return [
            {
                "class_id": int(cat["id"]),
                "class_name": str(cat["name"]),
                "gt_instances": len(coco_gt.getAnnIds(catIds=[int(cat["id"])])),
                "AP50": 0.0,
                "AP50_95": 0.0,
            }
            for cat in cats
        ]

    coco_dt = coco_gt.loadRes(pred_list)
    coco_eval = COCOeval(coco_gt, coco_dt, iouType=iou_type)
    coco_eval.evaluate()
    coco_eval.accumulate()

    precisions = coco_eval.eval["precision"]  # (T=10, R=101, K, A=4, M=3)
    rows: list[dict[str, Any]] = []
    for k_idx, cat in enumerate(cats):
        cid = int(cat["id"])
        gt_cnt = len(coco_gt.getAnnIds(catIds=[cid]))

        p_all = precisions[:, :, k_idx, 0, -1]
        valid_all = p_all[p_all > -1]
        ap50_95 = float(np.mean(valid_all)) if valid_all.size > 0 else 0.0

        p_50 = precisions[0, :, k_idx, 0, -1]
        valid_50 = p_50[p_50 > -1]
        ap50 = float(np.mean(valid_50)) if valid_50.size > 0 else 0.0

        rows.append(
            {
                "class_id": cid,
                "class_name": str(cat["name"]),
                "gt_instances": gt_cnt,
                "AP50": round(ap50, 4),
                "AP50_95": round(ap50_95, 4),
            }
        )
    return rows


def save_per_class_metrics_csv(
    box_rows: list[dict[str, Any]],
    seg_rows: list[dict[str, Any]] | None,
    out_csv: str | Path,
) -> Path:
    """Gộp bảng Per-Class AP của Box và Mask (nếu có) và xuất ra file CSV."""
    import csv

    seg_by_id = {int(r["class_id"]): r for r in (seg_rows or [])}
    merged: list[dict[str, Any]] = []
    for b in box_rows:
        cid = int(b["class_id"])
        s = seg_by_id.get(cid, {})
        merged.append(
            {
                "class_id": cid,
                "class_name": b["class_name"],
                "gt_instances": b["gt_instances"],
                "box_ap50": b["AP50"],
                "box_ap50_95": b["AP50_95"],
                "mask_ap50": s.get("AP50"),
                "mask_ap50_95": s.get("AP50_95"),
            }
        )

    out = Path(out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    if merged:
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(merged[0].keys()))
            writer.writeheader()
            writer.writerows(merged)
    return out
