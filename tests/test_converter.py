"""Kiểm thử chuyển đổi RLE, trích xuất Polygon chuẩn hóa và YOLO box/polygon lines."""

import numpy as np

from ovd_distill.data.converter import (
    boxes_xyxy_to_yolo_lines,
    extract_mask_polygons,
    mask_to_rle,
    polygons_to_yolo_lines,
    rle_to_mask,
)


def test_rle_roundtrip() -> None:
    mask = np.zeros((64, 80), dtype=bool)
    mask[10:40, 20:60] = True
    mask[0:5, 0:5] = True

    rle = mask_to_rle(mask)
    restored = rle_to_mask(rle)

    assert restored.shape == mask.shape
    assert np.array_equal(mask, restored)


def test_extract_mask_polygons_and_yolo_lines() -> None:
    mask = np.zeros((100, 200), dtype=bool)
    mask[20:70, 50:150] = True

    poly_norm, poly_px = extract_mask_polygons(mask, epsilon_ratio=0.002, min_area=100)
    assert len(poly_norm) == 1
    assert len(poly_px) == 1
    assert all(0.0 <= v <= 1.0 for v in poly_norm[0])

    lines = polygons_to_yolo_lines(class_id=2, polygons_norm=poly_norm)
    assert len(lines) == 1
    parts = lines[0].split()
    assert parts[0] == "2"
    assert len(parts) >= 7  # class_id + ít nhất 3 đỉnh (6 tọa độ)


def test_boxes_xyxy_to_yolo_lines() -> None:
    boxes = np.array([[20.0, 10.0, 60.0, 50.0]], dtype=np.float32)
    lines = boxes_xyxy_to_yolo_lines(boxes, class_ids=[1], image_w=100, image_h=100)
    assert len(lines) == 1
    cid, cx, cy, bw, bh = lines[0].split()
    assert cid == "1"
    assert float(cx) == 0.4
    assert float(cy) == 0.3
    assert float(bw) == 0.4
    assert float(bh) == 0.4
