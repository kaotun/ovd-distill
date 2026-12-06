"""Chạy Teacher tuần tự (Grounding DINO -> unload -> SAM2 -> unload) kèm Manifest resume cho T4."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from tqdm import tqdm

from ovd_distill.config import PipelineConfig
from ovd_distill.data.converter import mask_to_rle
from ovd_distill.teachers.grounding_dino import GroundingDINOTeacher
from ovd_distill.teachers.sam2 import SAM2Teacher

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


def collect_images(images_dir: str | Path, max_images: int | None = None) -> list[Path]:
    """Thu thập danh sách ảnh hợp lệ (sắp xếp cố định để tái lập)."""
    root = Path(images_dir)
    if not root.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục ảnh: {root}")
    paths = sorted(
        p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise FileNotFoundError(f"Không có ảnh hợp lệ nào trong {root}")
    if max_images is not None and max_images > 0:
        paths = paths[:max_images]
    return paths


class SequentialTeacherAnnotator:
    """Điều phối Grounding DINO và SAM2 chạy tuần tự để không tràn VRAM 16GB của T4."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.cache_dir = config.dataset.teacher_cache_dir
        self.dino_dir = self.cache_dir / "dino"
        self.sam2_dir = self.cache_dir / "sam2"
        self.manifest_path = self.cache_dir / "manifest.json"
        self.dino_dir.mkdir(parents=True, exist_ok=True)
        self.sam2_dir.mkdir(parents=True, exist_ok=True)

    def _load_manifest(self) -> dict[str, list[str]]:
        if self.manifest_path.exists():
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            return {
                "dino_done": list(data.get("dino_done", [])),
                "sam2_done": list(data.get("sam2_done", [])),
            }
        return {"dino_done": [], "sam2_done": []}

    def _save_manifest(self, manifest: dict[str, list[str]]) -> None:
        self.manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def run_all(self, device: str | None = None) -> Path:
        """Chạy đầy đủ Giai đoạn 1A (DINO) -> giải phóng VRAM -> Giai đoạn 1B (SAM2).

        Nếu cấu hình có `test_images_dir` tách riêng (ví dụ val2017 khi train trên train2017),
        tự động gán nhãn cache cho cả tập train và tập test để đánh giá công bằng Teacher ở Phase 6.
        """
        target_device = device or self.config.teacher.device
        image_paths = collect_images(
            self.config.dataset.raw_images_dir,
            max_images=self.config.dataset.max_images,
        )
        if (
            self.config.dataset.test_images_dir is not None
            and self.config.dataset.test_images_dir.exists()
            and self.config.dataset.test_images_dir.resolve()
            != self.config.dataset.raw_images_dir.resolve()
        ):
            test_paths = collect_images(
                self.config.dataset.test_images_dir,
                max_images=self.config.dataset.max_test_images,
            )
            seen = {p.stem for p in image_paths}
            image_paths = image_paths + [p for p in test_paths if p.stem not in seen]

        self.run_grounding_dino(image_paths, device=target_device)
        self.run_sam2(image_paths, device=target_device)
        return self.cache_dir

    def run_grounding_dino(self, image_paths: list[Path], device: str) -> None:
        """Giai đoạn 1A: Sinh bounding box bằng Grounding DINO rồi unload giải phóng VRAM."""
        manifest = self._load_manifest()
        done_set = set(manifest["dino_done"])
        pending = [p for p in image_paths if p.stem not in done_set]

        if not pending:
            logger.info("Grounding DINO: Tất cả %d ảnh đã có trong cache/manifest.", len(image_paths))
            return

        logger.info("Grounding DINO: Cần xử lý %d / %d ảnh.", len(pending), len(image_paths))
        teacher = GroundingDINOTeacher(
            model_id=self.config.teacher.dino_model_id,
            device=device,
            dtype=self.config.teacher.dino_dtype,
            box_threshold=self.config.filter.raw_dino_box_threshold,
            text_threshold=self.config.filter.raw_dino_text_threshold,
        )
        teacher.load()

        chunk_size = max(1, self.config.teacher.chunk_save_size)
        try:
            for idx, img_path in enumerate(tqdm(pending, desc="Teacher 1 (Grounding DINO)"), start=1):
                with Image.open(img_path) as im:
                    rgb = im.convert("RGB")
                    pred = teacher.predict(rgb, self.config.prompts.prompts)

                record = {
                    "image_name": img_path.name,
                    "image_stem": img_path.stem,
                    "width": pred.image_width,
                    "height": pred.image_height,
                    "boxes": pred.boxes.tolist(),
                    "scores": pred.scores.tolist(),
                    "labels": pred.labels,
                    "prompt_version": self.config.prompts.prompt_version,
                    "model_id": self.config.teacher.dino_model_id,
                }
                (self.dino_dir / f"{img_path.stem}.json").write_text(
                    json.dumps(record, ensure_ascii=False), encoding="utf-8"
                )
                done_set.add(img_path.stem)

                if idx % chunk_size == 0 or idx == len(pending):
                    manifest["dino_done"] = sorted(done_set)
                    self._save_manifest(manifest)
        finally:
            manifest["dino_done"] = sorted(done_set)
            self._save_manifest(manifest)
            teacher.unload()
            logger.info("Đã unload Grounding DINO và giải phóng VRAM.")

    def run_sam2(self, image_paths: list[Path], device: str) -> None:
        """Giai đoạn 1B: Đọc box từ cache, sinh mask bằng SAM2 rồi unload giải phóng VRAM."""
        manifest = self._load_manifest()
        done_set = set(manifest["sam2_done"])
        pending = [
            p
            for p in image_paths
            if p.stem not in done_set and (self.dino_dir / f"{p.stem}.json").exists()
        ]

        if not pending:
            logger.info("SAM2: Tất cả %d ảnh đã có mask trong cache/manifest.", len(image_paths))
            return

        logger.info("SAM2: Cần sinh mask cho %d ảnh.", len(pending))
        teacher = SAM2Teacher(
            model_id=self.config.teacher.sam2_model_id,
            device=device,
            dtype=self.config.teacher.sam2_dtype,
            box_chunk_size=self.config.teacher.sam2_box_chunk_size,
        )
        teacher.load()

        max_boxes = self.config.filter.max_boxes_per_image
        chunk_size = max(1, self.config.teacher.chunk_save_size)
        try:
            for idx, img_path in enumerate(tqdm(pending, desc="Teacher 2 (SAM2)"), start=1):
                dino_record = json.loads(
                    (self.dino_dir / f"{img_path.stem}.json").read_text(encoding="utf-8")
                )
                boxes = np.asarray(dino_record["boxes"], dtype=np.float32)
                scores = np.asarray(dino_record["scores"], dtype=np.float32)
                labels = list(dino_record["labels"])

                # Giữ tối đa max_boxes_per_image có score cao nhất để bảo vệ VRAM T4
                if len(boxes) > max_boxes:
                    top_idx = np.argsort(scores)[::-1][:max_boxes]
                    boxes = boxes[top_idx]
                    scores = scores[top_idx]
                    labels = [labels[i] for i in top_idx]

                if len(boxes) > 0:
                    with Image.open(img_path) as im:
                        rgb = im.convert("RGB")
                        mask_pred = teacher.predict(rgb, boxes)
                    masks_rle = [mask_to_rle(m) for m in mask_pred.masks]
                    iou_scores = mask_pred.iou_scores.tolist()
                else:
                    masks_rle = []
                    iou_scores = []

                sam2_record: dict[str, Any] = {
                    "image_name": dino_record["image_name"],
                    "image_stem": dino_record["image_stem"],
                    "width": dino_record["width"],
                    "height": dino_record["height"],
                    "boxes": boxes.tolist(),
                    "dino_scores": scores.tolist(),
                    "labels": labels,
                    "sam2_iou_scores": iou_scores,
                    "masks_rle": masks_rle,
                    "sam2_model_id": self.config.teacher.sam2_model_id,
                }
                (self.sam2_dir / f"{img_path.stem}.json").write_text(
                    json.dumps(sam2_record, ensure_ascii=False), encoding="utf-8"
                )
                done_set.add(img_path.stem)

                if idx % chunk_size == 0 or idx == len(pending):
                    manifest["sam2_done"] = sorted(done_set)
                    self._save_manifest(manifest)
        finally:
            manifest["sam2_done"] = sorted(done_set)
            self._save_manifest(manifest)
            teacher.unload()
            logger.info("Đã unload SAM2 và giải phóng VRAM.")
