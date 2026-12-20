"""Chuyển đổi giữa Binary Mask, RLE (nén gọn), YOLO Polygon, YOLO BBox và COCO Polygon."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def mask_to_rle(mask: np.ndarray) -> dict[str, Any]:
    """Nén binary mask (H, W) thành Run-Length Encoding gọn nhẹ để lưu cache JSON."""
    arr = np.asarray(mask, dtype=np.uint8)
    h, w = arr.shape[:2]
    flat = arr.ravel(order="C")
    if flat.size == 0:
        return {"size": [int(h), int(w)], "counts": []}

    # Tìm các vị trí chuyển giá trị 0 <-> 1
    diffs = np.where(flat[1:] != flat[:-1])[0] + 1
    starts = np.concatenate(([0], diffs))
    ends = np.concatenate((diffs, [flat.size]))
    lengths = (ends - starts).tolist()

    # Quy ước luôn bắt đầu bằng số lượng pixel 0
    if flat[0] == 1:
        lengths = [0] + lengths

    return {"size": [int(h), int(w)], "counts": lengths}


def rle_to_mask(rle: dict[str, Any]) -> np.ndarray:
    """Giải nén RLE từ cache thành binary mask (H, W) kiểu bool."""
    h, w = rle["size"]
    counts = rle["counts"]
    if not counts:
        return np.zeros((h, w), dtype=bool)

    flat = np.zeros(h * w, dtype=bool)
    pos = 0
    val = False
    for length in counts:
        if val and length > 0:
            flat[pos : pos + length] = True
        pos += length
        val = not val
    return flat.reshape((h, w), order="C")


def extract_mask_polygons(
    mask: np.ndarray,
    epsilon_ratio: float = 0.002,
    min_area: int = 100,
) -> tuple[list[list[float]], list[list[float]]]:
    """Trích xuất polygon từ binary mask (H, W).

    Trả về tuple `(polygons_norm, polygons_px)`:
    - `polygons_norm`: danh sách polygon chuẩn hóa [0, 1] cho YOLO-seg `[x1, y1, ...]`
    - `polygons_px`: danh sách polygon tọa độ pixel cho COCO JSON `[x1, y1, ...]`
    """
    arr = np.asarray(mask, dtype=np.uint8)
    h, w = arr.shape[:2]
    if h == 0 or w == 0 or arr.max() == 0:
        return [], []

    mask_u8 = (arr > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    polygons_norm: list[list[float]] = []
    polygons_px: list[list[float]] = []

    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        epsilon = epsilon_ratio * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        if len(approx) < 3:
            continue

        coords = approx.reshape(-1, 2).astype(np.float64)
        px_coords = coords.copy()
        px_coords[:, 0] = np.clip(px_coords[:, 0], 0.0, float(w))
        px_coords[:, 1] = np.clip(px_coords[:, 1], 0.0, float(h))

        norm_coords = coords.copy()
        norm_coords[:, 0] = np.clip(norm_coords[:, 0] / w, 0.0, 1.0)
        norm_coords[:, 1] = np.clip(norm_coords[:, 1] / h, 0.0, 1.0)

        polygons_px.append([round(float(v), 2) for v in px_coords.ravel()])
        polygons_norm.append([round(float(v), 6) for v in norm_coords.ravel()])

    return polygons_norm, polygons_px


def polygons_to_yolo_lines(
    class_id: int,
    polygons_norm: list[list[float]],
) -> list[str]:
    """Định dạng danh sách polygon chuẩn hóa thành các dòng nhãn YOLO-seg."""
    lines: list[str] = []
    for poly in polygons_norm:
        if len(poly) < 6:
            continue
        coords_str = " ".join(f"{v:.6f}" for v in poly)
        lines.append(f"{class_id} {coords_str}")
    return lines


def boxes_xyxy_to_yolo_lines(
    boxes_xyxy: np.ndarray,
    class_ids: list[int],
    image_w: int,
    image_h: int,
) -> list[str]:
    """Chuyển box (N, 4) xyxy sang định dạng YOLO-detect (`class_id cx cy w h`)."""
    lines: list[str] = []
    for (x1, y1, x2, y2), cid in zip(boxes_xyxy, class_ids):
        cx = max(0.0, min(1.0, ((float(x1) + float(x2)) / 2.0) / image_w))
        cy = max(0.0, min(1.0, ((float(y1) + float(y2)) / 2.0) / image_h))
        bw = max(0.0, min(1.0, (float(x2) - float(x1)) / image_w))
        bh = max(0.0, min(1.0, (float(y2) - float(y1)) / image_h))
        if bw <= 0 or bh <= 0:
            continue
        lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines
