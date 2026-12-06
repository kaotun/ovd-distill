"""Xuất dữ liệu sang định dạng COCO JSON chuẩn (hỗ trợ cả Detection, Segmentation & Prediction)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class COCOExporter:
    """Tạo file COCO annotations.json để huấn luyện kiểm toán và đánh giá bằng pycocotools."""

    def __init__(self, class_names: list[str]) -> None:
        self.class_names = list(class_names)
        self._images: list[dict[str, Any]] = []
        self._annotations: list[dict[str, Any]] = []
        self._ann_id = 1

    def add_image(
        self,
        image_id: int,
        file_name: str,
        width: int,
        height: int,
        instances: list[dict[str, Any]],
    ) -> None:
        """Thêm 1 ảnh và danh sách đối tượng của ảnh đó vào COCO dict.

        Mỗi phần tử trong `instances` cần có:
        - `class_id` (int)
        - `bbox_xyxy` (list[float] dài 4)
        - `polygons_px` (list[list[float]], tùy chọn)
        - `area` (float, tùy chọn)
        - `teacher_score` (float, tùy chọn)
        """
        self._images.append(
            {
                "id": int(image_id),
                "file_name": str(file_name),
                "width": int(width),
                "height": int(height),
            }
        )

        for inst in instances:
            x1, y1, x2, y2 = [float(v) for v in inst["bbox_xyxy"]]
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            if bw <= 0 or bh <= 0:
                continue

            area = float(inst.get("area", bw * bh))
            ann: dict[str, Any] = {
                "id": self._ann_id,
                "image_id": int(image_id),
                "category_id": int(inst["class_id"]),
                "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                "area": round(area, 2),
                "iscrowd": 0,
            }
            polygons_px = inst.get("polygons_px")
            if polygons_px:
                ann["segmentation"] = polygons_px
            if "teacher_score" in inst and inst["teacher_score"] is not None:
                ann["teacher_score"] = round(float(inst["teacher_score"]), 4)

            self._annotations.append(ann)
            self._ann_id += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "images": self._images,
            "annotations": self._annotations,
            "categories": [
                {"id": idx, "name": name} for idx, name in enumerate(self.class_names)
            ],
        }

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return out_path
