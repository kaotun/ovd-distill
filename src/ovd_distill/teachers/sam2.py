"""SAM2 Teacher: sinh instance mask từ box prompt với cơ chế chunking bảo vệ VRAM T4."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from PIL import Image

from ovd_distill.teachers.base import BaseTeacher, MaskPrediction
from ovd_distill.utils.device import safe_dtype

logger = logging.getLogger(__name__)


class SAM2Teacher(BaseTeacher):
    """Teacher 2: Sinh binary instance mask từ bounding box của Grounding DINO."""

    def __init__(
        self,
        model_id: str = "facebook/sam2.1-hiera-small",
        device: str = "cuda",
        dtype: str = "float16",
        box_chunk_size: int = 16,
    ) -> None:
        super().__init__(device=device)
        self.model_id = model_id
        self.dtype = dtype
        self.box_chunk_size = max(1, box_chunk_size)
        self._torch_dtype: Any = None

    def load(self) -> None:
        from transformers import Sam2Model, Sam2Processor

        self._torch_dtype = safe_dtype(self.device, self.dtype)
        logger.info("Đang nạp SAM2 (%s, %s) lên %s...", self.model_id, self._torch_dtype, self.device)
        self.processor = Sam2Processor.from_pretrained(self.model_id)
        self.model = Sam2Model.from_pretrained(
            self.model_id, torch_dtype=self._torch_dtype
        ).to(self.device)
        self.model.eval()

    def predict(
        self,
        image: Image.Image,
        boxes_xyxy: np.ndarray,
    ) -> MaskPrediction:
        import torch

        if not self.is_loaded:
            self.load()

        rgb_image = image.convert("RGB")
        w, h = rgb_image.size

        if boxes_xyxy is None or len(boxes_xyxy) == 0:
            return MaskPrediction(
                masks=np.empty((0, h, w), dtype=bool),
                iou_scores=np.empty((0,), dtype=np.float32),
                boxes=np.empty((0, 4), dtype=np.float32),
            )

        boxes_arr = np.asarray(boxes_xyxy, dtype=np.float32)
        all_masks: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []

        # Chia nhỏ danh sách box theo chunk để tránh OOM khi ảnh có quá nhiều đối tượng trên T4
        for start in range(0, len(boxes_arr), self.box_chunk_size):
            chunk_boxes = boxes_arr[start : start + self.box_chunk_size]
            # Sam2Processor nhận input_boxes dạng list 3 chiều: [batch=1, num_boxes, 4]
            input_boxes = [chunk_boxes.tolist()]

            inputs = self.processor(
                images=rgb_image,
                input_boxes=input_boxes,
                return_tensors="pt",
            ).to(self.device)

            with torch.inference_mode():
                outputs = self.model(**inputs, multimask_output=False)

            post_masks = self.processor.post_process_masks(
                outputs.pred_masks.detach().cpu(),
                inputs["original_sizes"].detach().cpu()
                if torch.is_tensor(inputs["original_sizes"])
                else inputs["original_sizes"],
            )[0]

            # post_masks có shape (num_boxes, num_masks, H, W)
            if post_masks.ndim == 4:
                chunk_masks = post_masks[:, 0].numpy() > 0.0
            else:
                chunk_masks = post_masks.numpy() > 0.0

            iou_t = outputs.iou_scores.detach().cpu()
            # iou_scores thường có shape (batch=1, num_boxes, num_masks) hoặc (num_boxes, num_masks)
            if iou_t.ndim == 3:
                chunk_iou = iou_t[0, :, 0].numpy().astype(np.float32)
            elif iou_t.ndim == 2:
                chunk_iou = iou_t[:, 0].numpy().astype(np.float32)
            else:
                chunk_iou = iou_t.numpy().astype(np.float32)

            all_masks.append(chunk_masks.astype(bool))
            all_scores.append(chunk_iou)

        return MaskPrediction(
            masks=np.concatenate(all_masks, axis=0),
            iou_scores=np.concatenate(all_scores, axis=0),
            boxes=boxes_arr,
        )
