"""Kiểm thử xuất định dạng COCO JSON (bbox + segmentation polygon + teacher_score)."""

import json
from pathlib import Path

from ovd_distill.data.coco_exporter import COCOExporter
from ovd_distill.evaluation.coco_metrics import build_aligned_coco_gt_for_test


def test_coco_exporter_writes_valid_schema(tmp_path: Path) -> None:
    exporter = COCOExporter(["person", "car"])
    exporter.add_image(
        image_id=1,
        file_name="img_001.jpg",
        width=640,
        height=480,
        instances=[
            {
                "class_id": 1,
                "bbox_xyxy": [100.0, 50.0, 300.0, 200.0],
                "polygons_px": [[100.0, 50.0, 300.0, 50.0, 300.0, 200.0, 100.0, 200.0]],
                "area": 30000.0,
                "teacher_score": 0.8421,
            }
        ],
    )
    out = exporter.save(tmp_path / "annotations.json")
    data = json.loads(out.read_text(encoding="utf-8"))

    assert len(data["images"]) == 1
    assert len(data["categories"]) == 2
    assert data["annotations"][0]["bbox"] == [100.0, 50.0, 200.0, 150.0]
    assert data["annotations"][0]["category_id"] == 1
    assert data["annotations"][0]["teacher_score"] == 0.8421
    assert "segmentation" in data["annotations"][0]


def test_build_aligned_coco_gt_for_test(tmp_path: Path) -> None:
    raw_coco = {
        "images": [
            {"id": 139, "file_name": "000000000139.jpg", "width": 640, "height": 426},
            {"id": 999, "file_name": "not_in_test.jpg", "width": 640, "height": 480},
        ],
        "annotations": [
            {"id": 1, "image_id": 139, "category_id": 1, "bbox": [10, 20, 30, 40], "area": 1200, "iscrowd": 0},
            {"id": 2, "image_id": 139, "category_id": 18, "bbox": [50, 50, 20, 20], "area": 400, "iscrowd": 0},
            {"id": 3, "image_id": 139, "category_id": 62, "bbox": [0, 0, 10, 10], "area": 100, "iscrowd": 0},  # chair -> bỏ qua
            {"id": 4, "image_id": 999, "category_id": 1, "bbox": [0, 0, 10, 10], "area": 100, "iscrowd": 0},
        ],
        "categories": [
            {"id": 1, "name": "person"},
            {"id": 18, "name": "dog"},
            {"id": 62, "name": "chair"},
        ],
    }
    raw_path = tmp_path / "instances_val2017.json"
    raw_path.write_text(json.dumps(raw_coco), encoding="utf-8")

    out_path = build_aligned_coco_gt_for_test(
        raw_gt_json_path=raw_path,
        test_image_id_map={"000000000139.jpg": 7},
        canonical_classes=["person", "car", "dog"],
        out_path=tmp_path / "aligned_gt.json",
    )
    aligned = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(aligned["images"]) == 1
    assert aligned["images"][0]["id"] == 7
    assert len(aligned["annotations"]) == 2
    assert {a["category_id"] for a in aligned["annotations"]} == {0, 2}

