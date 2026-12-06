"""Trực quan hóa đối chiếu chất lượng giữa Teacher và Student (ca tốt và ca lỗi)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


def render_comparison_grid(
    image_paths: list[str | Path],
    student_checkpoint: str | Path,
    teacher_cache_dir: str | Path,
    out_path: str | Path,
    imgsz: int = 512,
    conf: float = 0.25,
    max_images: int = 6,
) -> Path:
    """Tạo ảnh lưới so sánh cạnh nhau: Ảnh gốc | Teacher Cache | Student YOLO."""
    import json
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ultralytics import YOLO

    from ovd_distill.data.converter import rle_to_mask

    yolo = YOLO(str(student_checkpoint))
    sam2_dir = Path(teacher_cache_dir) / "sam2"
    selected = [Path(p) for p in image_paths[:max_images]]

    fig, axes = plt.subplots(len(selected), 3, figsize=(15, 4 * max(1, len(selected))))
    if len(selected) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, img_path in enumerate(selected):
        bgr = cv2.imread(str(img_path))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Cột 1: Ảnh gốc
        axes[row_idx, 0].imshow(rgb)
        axes[row_idx, 0].set_title(f"Original: {img_path.name}", fontsize=10)
        axes[row_idx, 0].axis("off")

        # Cột 2: Teacher (Grounding DINO + SAM2 cache)
        teacher_vis = rgb.copy()
        cache_file = sam2_dir / f"{img_path.stem}.json"
        if cache_file.exists():
            rec: dict[str, Any] = json.loads(cache_file.read_text(encoding="utf-8"))
            for idx, rle in enumerate(rec.get("masks_rle", [])):
                mask = rle_to_mask(rle)
                color = np.array([(idx * 73) % 255, (idx * 151 + 80) % 255, (idx * 199 + 40) % 255])
                teacher_vis[mask] = (0.55 * teacher_vis[mask] + 0.45 * color).astype(np.uint8)
            for box, lbl in zip(rec.get("boxes", []), rec.get("labels", [])):
                x1, y1, x2, y2 = [int(v) for v in box]
                cv2.rectangle(teacher_vis, (x1, y1), (x2, y2), (34, 197, 94), 2)
                cv2.putText(teacher_vis, str(lbl), (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (34, 197, 94), 1)

        axes[row_idx, 1].imshow(teacher_vis)
        axes[row_idx, 1].set_title("Teacher (Grounding DINO + SAM2)", fontsize=10)
        axes[row_idx, 1].axis("off")

        # Cột 3: Student YOLO
        res = yolo.predict(source=str(img_path), imgsz=imgsz, conf=conf, verbose=False)[0]
        student_bgr = res.plot()
        student_rgb = cv2.cvtColor(student_bgr, cv2.COLOR_BGR2RGB)
        axes[row_idx, 2].imshow(student_rgb)
        axes[row_idx, 2].set_title("Student (YOLO-seg)", fontsize=10)
        axes[row_idx, 2].axis("off")

    plt.tight_layout()
    save_path = Path(out_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path
