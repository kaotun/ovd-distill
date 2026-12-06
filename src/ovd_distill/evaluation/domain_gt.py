"""Chuẩn hóa Human Ground Truth đa định dạng (COCO JSON / Pascal VOC XML / YOLO TXT) & đánh giá Zero-Shot Domain."""

from __future__ import annotations

import json
import logging
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import yaml

from ovd_distill.config import PromptConfig
from ovd_distill.data.label_mapper import LabelMapper
from ovd_distill.evaluation.coco_metrics import evaluate_coco_predictions

logger = logging.getLogger(__name__)


def _read_image_hw(img_path: Path) -> tuple[int, int]:
    arr = cv2.imread(str(img_path))
    if arr is None:
        return (0, 0)
    return int(arr.shape[0]), int(arr.shape[1])


def _load_yolo_class_names(search_root: Path) -> dict[int, str]:
    for yaml_file in sorted(search_root.rglob("*.yaml")) + sorted(search_root.rglob("*.yml")):
        try:
            data = yaml.safe_load(yaml_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict) or "names" not in data:
            continue
        names = data["names"]
        if isinstance(names, list):
            return {idx: str(n) for idx, n in enumerate(names)}
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
    return {}


def build_aligned_domain_gt_for_test(
    dataset_root: str | Path,
    test_images_dir: str | Path,
    test_image_id_map: dict[str, int],
    prompt_config: PromptConfig,
    out_path: str | Path,
) -> tuple[Path, dict[str, Any]]:
    """Tự động phát hiện và chuyển đổi Human GT (COCO JSON, Pascal VOC XML hoặc YOLO TXT) sang COCO JSON chuẩn.

    Sử dụng `LabelMapper` để ánh xạ tên lớp thô của dataset ngoài (vd: `Hardhat` -> `helmet`,
    `Safety Vest` -> `safety_vest`) và tự động bỏ qua các lớp âm tính/ngoài mục tiêu (vd: `NO-Hardhat`, `Person`).
    """
    root = Path(dataset_root)
    test_img_dir = Path(test_images_dir)
    mapper = LabelMapper(prompt_config)

    aligned_images: list[dict[str, Any]] = []
    img_hw_by_name: dict[str, tuple[int, int]] = {}
    for fname, img_id in sorted(test_image_id_map.items(), key=lambda kv: kv[1]):
        p = test_img_dir / fname
        h, w = _read_image_hw(p) if p.exists() else (0, 0)
        img_hw_by_name[fname] = (h, w)
        aligned_images.append({"id": int(img_id), "file_name": fname, "width": w, "height": h})

    aligned_anns: list[dict[str, Any]] = []
    detected_format = "none"
    gt_counts: Counter[str] = Counter()

    # 1. Thử tìm COCO JSON chứa đồng thời 'images', 'annotations', 'categories'
    coco_candidates = [
        p
        for p in sorted(root.rglob("*.json"))
        if "teacher_cache" not in str(p) and "processed" not in str(p)
    ]
    for jf in coco_candidates:
        try:
            raw = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(raw, dict) or not {"images", "annotations", "categories"}.issubset(raw.keys()):
            continue

        raw_img_to_fname = {
            int(im["id"]): Path(str(im.get("file_name", ""))).name for im in raw.get("images", [])
        }
        matched_fnames = set(raw_img_to_fname.values()) & set(test_image_id_map.keys())
        if not matched_fnames:
            continue

        cat_map: dict[int, tuple[int, str]] = {}
        for cat in raw.get("categories", []):
            mapped = mapper.map_label(str(cat.get("name", "")))
            if mapped is not None:
                cat_map[int(cat["id"])] = (mapped.class_id, mapped.canonical_name)

        detected_format = f"coco_json ({jf.name})"
        ann_id = 1
        for ann in raw.get("annotations", []):
            fname = raw_img_to_fname.get(int(ann["image_id"]))
            cid_pair = cat_map.get(int(ann["category_id"]))
            if fname not in test_image_id_map or cid_pair is None:
                continue
            cid, cname = cid_pair
            bbox = [float(v) for v in ann["bbox"]]
            area = float(ann.get("area", max(0.0, bbox[2] * bbox[3])))
            new_ann: dict[str, Any] = {
                "id": ann_id,
                "image_id": int(test_image_id_map[fname]),
                "category_id": cid,
                "bbox": [round(v, 2) for v in bbox],
                "area": round(area, 2),
                "iscrowd": int(ann.get("iscrowd", 0)),
            }
            if "segmentation" in ann and ann["segmentation"]:
                new_ann["segmentation"] = ann["segmentation"]
            aligned_anns.append(new_ann)
            gt_counts[cname] += 1
            ann_id += 1
        break

    # 2. Nếu chưa khớp COCO JSON -> thử tìm Pascal VOC XML (*.xml trùng stem với ảnh test)
    if detected_format == "none":
        xml_by_stem = {p.stem: p for p in sorted(root.rglob("*.xml"))}
        test_stems = {Path(fn).stem: fn for fn in test_image_id_map}
        matched_stems = set(xml_by_stem.keys()) & set(test_stems.keys())
        if matched_stems:
            detected_format = "pascal_voc_xml"
            ann_id = 1
            for stem in sorted(matched_stems):
                fname = test_stems[stem]
                tree = ET.parse(xml_by_stem[stem])
                xml_root = tree.getroot()
                for obj in xml_root.findall("object"):
                    name_el = obj.find("name")
                    box_el = obj.find("bndbox")
                    if name_el is None or box_el is None or not name_el.text:
                        continue
                    mapped = mapper.map_label(name_el.text)
                    if mapped is None:
                        continue
                    xmin = float(box_el.findtext("xmin", "0"))
                    ymin = float(box_el.findtext("ymin", "0"))
                    xmax = float(box_el.findtext("xmax", "0"))
                    ymax = float(box_el.findtext("ymax", "0"))
                    bw = max(0.0, xmax - xmin)
                    bh = max(0.0, ymax - ymin)
                    if bw <= 1.0 or bh <= 1.0:
                        continue
                    aligned_anns.append(
                        {
                            "id": ann_id,
                            "image_id": int(test_image_id_map[fname]),
                            "category_id": mapped.class_id,
                            "bbox": [round(xmin, 2), round(ymin, 2), round(bw, 2), round(bh, 2)],
                            "area": round(bw * bh, 2),
                            "iscrowd": 0,
                        }
                    )
                    gt_counts[mapped.canonical_name] += 1
                    ann_id += 1

    # 3. Nếu chưa khớp XML -> thử tìm YOLO TXT + data.yaml
    if detected_format == "none":
        yolo_names = _load_yolo_class_names(root)
        txt_by_stem = {
            p.stem: p
            for p in sorted(root.rglob("*.txt"))
            if p.parent.name == "labels" and "processed" not in str(p)
        }
        test_stems = {Path(fn).stem: fn for fn in test_image_id_map}
        matched_stems = set(txt_by_stem.keys()) & set(test_stems.keys())
        if matched_stems and yolo_names:
            detected_format = "yolo_txt"
            ann_id = 1
            for stem in sorted(matched_stems):
                fname = test_stems[stem]
                img_h, img_w = img_hw_by_name.get(fname, (0, 0))
                if img_h <= 0 or img_w <= 0:
                    continue
                lines = txt_by_stem[stem].read_text(encoding="utf-8").splitlines()
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    raw_cid = int(float(parts[0]))
                    raw_cname = yolo_names.get(raw_cid, "")
                    mapped = mapper.map_label(raw_cname)
                    if mapped is None:
                        continue
                    coords = [float(v) for v in parts[1:]]
                    if len(coords) == 4:
                        cx, cy, nw, nh = coords
                        bw = nw * img_w
                        bh = nh * img_h
                        xmin = (cx * img_w) - bw / 2.0
                        ymin = (cy * img_h) - bh / 2.0
                    else:
                        xs = [coords[i] * img_w for i in range(0, len(coords), 2)]
                        ys = [coords[i] * img_h for i in range(1, len(coords), 2)]
                        xmin, xmax = min(xs), max(xs)
                        ymin, ymax = min(ys), max(ys)
                        bw = xmax - xmin
                        bh = ymax - ymin
                    if bw <= 1.0 or bh <= 1.0:
                        continue
                    aligned_anns.append(
                        {
                            "id": ann_id,
                            "image_id": int(test_image_id_map[fname]),
                            "category_id": mapped.class_id,
                            "bbox": [round(xmin, 2), round(ymin, 2), round(bw, 2), round(bh, 2)],
                            "area": round(bw * bh, 2),
                            "iscrowd": 0,
                        }
                    )
                    gt_counts[mapped.canonical_name] += 1
                    ann_id += 1

    aligned_coco = {
        "images": aligned_images,
        "annotations": aligned_anns,
        "categories": [
            {"id": i, "name": name} for i, name in enumerate(prompt_config.canonical_classes)
        ],
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(aligned_coco, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "detected_format": detected_format,
        "num_test_images": len(aligned_images),
        "num_gt_annotations": len(aligned_anns),
        "gt_counts_by_class": {
            c: int(gt_counts.get(c, 0)) for c in prompt_config.canonical_classes
        },
    }
    return out, summary


def evaluate_zero_shot_coco_yolo_baseline(
    model_weights: str | Path,
    test_images_dir: str | Path,
    test_image_id_map: dict[str, int],
    gt_json_path: str | Path,
    prompt_config: PromptConfig,
    imgsz: int = 640,
    conf: float = 0.25,
    device: str = "auto",
) -> dict[str, Any]:
    """Chấm điểm YOLO gốc pretrained COCO-80 trực tiếp trên domain mới (chứng minh 0% mAP khi ngoài từ điển COCO)."""
    from ultralytics import YOLO
    from ovd_distill.utils.device import free_vram

    yolo = YOLO(str(model_weights))
    mapper = LabelMapper(prompt_config)
    img_dir = Path(test_images_dir)

    raw_coco_counts: Counter[str] = Counter()
    mapped_preds: list[dict[str, Any]] = []

    try:
        for img_name, img_id in sorted(test_image_id_map.items(), key=lambda kv: kv[1]):
            img_path = img_dir / img_name
            if not img_path.exists():
                continue
            res_list = yolo.predict(
                source=str(img_path), imgsz=imgsz, conf=conf, device=device, verbose=False
            )
            if not res_list or res_list[0].boxes is None or len(res_list[0].boxes) == 0:
                continue
            res = res_list[0]
            boxes = res.boxes.xyxy.cpu().numpy()
            scores = res.boxes.conf.cpu().numpy()
            cids = res.boxes.cls.cpu().numpy().astype(int)
            names_map = res.names or yolo.names

            for box, sc, cid in zip(boxes, scores, cids):
                raw_name = str(names_map.get(int(cid), cid))
                raw_coco_counts[raw_name] += 1
                mapped = mapper.map_label(raw_name)
                if mapped is None:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box]
                mapped_preds.append(
                    {
                        "image_id": int(img_id),
                        "category_id": mapped.class_id,
                        "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                        "score": round(float(sc), 4),
                    }
                )
    finally:
        del yolo
        free_vram()

    bbox_metrics = evaluate_coco_predictions(gt_json_path, mapped_preds, iou_type="bbox")
    return {
        "model": str(model_weights),
        "num_mapped_predictions": len(mapped_preds),
        "raw_coco_top_predictions": dict(raw_coco_counts.most_common(10)),
        "bbox": bbox_metrics,
    }
