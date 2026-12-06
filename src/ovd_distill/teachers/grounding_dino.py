"""Grounding DINO Teacher: nạp FP32 + suy luận torch.autocast(FP16) tối ưu cho T4."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from PIL import Image

from ovd_distill.teachers.base import BaseTeacher, DetectionPrediction
from ovd_distill.utils.device import safe_dtype

logger = logging.getLogger(__name__)


class GroundingDINOTeacher(BaseTeacher):
    """Teacher 1: Định vị đối tượng bằng text prompt thông qua HuggingFace Grounding DINO."""

    def __init__(
        self,
        model_id: str = "IDEA-Research/grounding-dino-base",
        device: str = "cuda",
        dtype: str = "float16",
        box_threshold: float = 0.25,
        text_threshold: float = 0.25,
    ) -> None:
        super().__init__(device=device)
        self.model_id = model_id
        self.dtype = dtype
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self._autocast_dtype: Any = None

    def load(self) -> None:
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self._autocast_dtype = safe_dtype(self.device, self.dtype)
        logger.info("Đang nạp Grounding DINO (%s) lên %s...", self.model_id, self.device)
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        # Quan trọng: Luôn nạp Grounding DINO ở float32 để tránh lỗi lệch dtype nội bộ,
        # sau đó dùng torch.autocast(float16) khi chạy trên GPU T4.
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            self.model_id, torch_dtype=torch.float32
        ).to(self.device)
        self.model.eval()

    @staticmethod
    def build_query(prompts: str | list[str] | tuple[str, ...]) -> str:
        """Chuẩn hóa danh sách prompt thành chuỗi phân cách bởi dấu chấm cho Grounding DINO."""
        if isinstance(prompts, str):
            text = prompts.strip().lower()
            return text if text.endswith(".") else f"{text}."
        cleaned = [str(p).strip().lower().rstrip(".") for p in prompts if str(p).strip()]
        if not cleaned:
            raise ValueError("Danh sách text prompt không được rỗng.")
        return ". ".join(cleaned) + "."

    def predict(
        self,
        image: Image.Image,
        prompts: str | list[str],
    ) -> DetectionPrediction:
        import torch

        if not self.is_loaded:
            self.load()

        rgb_image = image.convert("RGB")
        w, h = rgb_image.size
        text_query = self.build_query(prompts)

        inputs = self.processor(images=rgb_image, text=text_query, return_tensors="pt").to(
            self.device
        )

        use_amp = self.device.startswith("cuda") and self._autocast_dtype != torch.float32
        with torch.inference_mode(), torch.autocast(
            "cuda", dtype=self._autocast_dtype, enabled=use_amp
        ):
            outputs = self.model(**inputs)

        # Hỗ trợ tương thích tham số threshold của transformers các phiên bản
        try:
            results = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs["input_ids"],
                box_threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                target_sizes=[(h, w)],
            )[0]
        except TypeError:
            results = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs["input_ids"],
                threshold=self.box_threshold,
                target_sizes=[(h, w)],
            )[0]

        boxes = results["boxes"].detach().cpu().numpy().astype(np.float32)
        scores = results["scores"].detach().cpu().numpy().astype(np.float32)
        raw_labels = results.get("text_labels", results.get("labels", []))
        labels = [str(lbl).strip() for lbl in raw_labels]

        if len(boxes) == 0:
            return DetectionPrediction(
                boxes=np.empty((0, 4), dtype=np.float32),
                scores=np.empty((0,), dtype=np.float32),
                labels=[],
                image_width=w,
                image_height=h,
            )

        return DetectionPrediction(
            boxes=boxes,
            scores=scores,
            labels=labels,
            image_width=w,
            image_height=h,
        )
