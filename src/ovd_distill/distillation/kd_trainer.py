"""Cấp 3: Custom Ultralytics SegmentationTrainer tích hợp Feature-Level KD (DINOv2) & Confidence Weighting."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from ovd_distill.config import KDConfig

logger = logging.getLogger(__name__)


def _extract_patch_grid(dino_model: Any, images_01: Any) -> Any:
    """Trích xuất feature map 2D (B, C_t, H_p, W_p) từ DINOv2 trên batch ảnh [0, 1]."""
    import torch
    import torch.nn.functional as F

    # Chuẩn hóa ImageNet cho DINOv2
    mean = images_01.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = images_01.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    x = (images_01 - mean) / std

    # DINOv2 dùng patch size 14 -> dùng 280x280 (20x20 = 400 tokens, khớp đúng lưới P5 của YOLO imgsz=640, nhanh gấp ~2.5-3x so với 448)
    target_hw = 280
    if x.shape[-2] != target_hw or x.shape[-1] != target_hw:
        x = F.interpolate(x, size=(target_hw, target_hw), mode="bilinear", align_corners=False)

    with torch.no_grad():
        out = dino_model(pixel_values=x)
        # Bỏ CLS token (+ register tokens nếu có), giữ lại đúng (target_hw // 14)^2 = 400 patch tokens
        gh = gw = target_hw // 14
        n_patches = gh * gw
        tokens = out.last_hidden_state[:, -n_patches:, :]  # (B, N_p, C_t)
        grid = tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[2], gh, gw)
    return grid


def compute_feature_kd_loss(
    student_feats: list[Any],
    teacher_grid: Any,
    projectors: Any,
) -> Any:
    """Tính Cosine Alignment Loss đa tỷ lệ giữa Student P4/P5 và Teacher DINOv2 grid."""
    import torch
    import torch.nn.functional as F

    # Chỉ chưng cất 2 tầng giàu ngữ nghĩa nhất (P4, P5 — 2 phần tử cuối) để giữ tốc độ & tối ưu cho detection/seg
    selected_indices = list(range(max(0, len(student_feats) - 2), len(student_feats)))
    losses = []
    for idx in selected_indices:
        s_feat = student_feats[idx]
        proj = projectors[idx](s_feat.float())
        t_resized = F.interpolate(
            teacher_grid.float(), size=proj.shape[-2:], mode="bilinear", align_corners=False
        )
        proj_norm = F.normalize(proj, dim=1)
        t_norm = F.normalize(t_resized, dim=1)
        # 1 - cosine_similarity trung bình trên toàn ảnh
        cos_loss = (1.0 - (proj_norm * t_norm).sum(dim=1)).mean()
        losses.append(cos_loss)

    if not losses:
        return torch.tensor(0.0, device=teacher_grid.device)
    return sum(losses) / len(losses)


def build_kd_segmentation_trainer_class(
    kd_config: KDConfig,
    train_scores_path: str | Path | None = None,
) -> type[Any]:
    """Tạo lớp Trainer kế thừa Ultralytics SegmentationTrainer cho Feature KD + Batch Confidence Weighting."""
    import torch
    from torch import nn
    from ultralytics.models.yolo.segment import SegmentationTrainer
    from ultralytics.utils.torch_utils import unwrap_model

    score_lookup: dict[str, float] = {}
    if train_scores_path is not None and Path(train_scores_path).exists():
        raw_scores = json.loads(Path(train_scores_path).read_text(encoding="utf-8"))
        score_lookup = {Path(k).name: float(v) for k, v in raw_scores.items()}

    class KDSegmentationTrainer(SegmentationTrainer):
        """Huấn luyện Student kết hợp Feature Distillation (DINOv2) và trọng số tin cậy."""

        def _init_kd_components(self) -> None:
            if getattr(self, "_kd_initialized", False):
                return
            self._kd_initialized = True
            self._latest_feats: list[Any] = []
            self._kd_projectors: nn.ModuleList | None = None
            self._kd_proj_opt: torch.optim.Optimizer | None = None
            self._teacher_dino: Any = None
            self._kd_dtype = torch.float16 if str(self.device).startswith("cuda") else torch.float32

            # Gắn forward_pre_hook vào tầng Segment cuối cùng để lấy [P3, P4, P5] độc lập với backbone v8/v11
            base_model = unwrap_model(self.model)
            detect_head = base_model.model[-1]
            detect_head.register_forward_pre_hook(self._capture_neck_features)

            if kd_config.enabled:
                try:
                    from transformers import AutoModel

                    logger.info("Đang nạp Feature Teacher (%s) cho KD...", kd_config.teacher_backbone)
                    self._teacher_dino = AutoModel.from_pretrained(
                        kd_config.teacher_backbone, torch_dtype=self._kd_dtype
                    ).to(self.device)
                    self._teacher_dino.eval()
                    for p in self._teacher_dino.parameters():
                        p.requires_grad_(False)
                except Exception as exc:
                    logger.warning("Không thể nạp %s, tắt Feature KD: %s", kd_config.teacher_backbone, exc)
                    self._teacher_dino = None

            # Bọc hàm loss của model để cộng thêm KD loss và nhân trọng số tin cậy theo batch
            orig_loss_fn = base_model.loss

            def kd_loss_wrapper(batch: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
                self._latest_feats = []
                loss, loss_items = orig_loss_fn(batch, *args, **kwargs)

                # 1. Batch confidence weighting từ Teacher scores
                if score_lookup and "im_file" in batch:
                    batch_weights = [
                        score_lookup.get(Path(f).name, 0.75) for f in batch["im_file"]
                    ]
                    mean_w = sum(batch_weights) / max(1, len(batch_weights))
                    # Chuẩn hóa an toàn quanh [0.6, 1.4] để không làm bất ổn gradient
                    scale_w = max(0.6, min(1.4, mean_w / 0.65))
                    loss = loss * scale_w

                # 2. Feature-Level KD từ DINOv2 trên chính ảnh đã augment (Mosaic/CopyPaste-safe)
                if self._teacher_dino is not None and self._latest_feats:
                    if self._kd_projectors is None:
                        t_dim = int(self._teacher_dino.config.hidden_size)
                        self._kd_projectors = nn.ModuleList(
                            [nn.Conv2d(int(f.shape[1]), t_dim, kernel_size=1) for f in self._latest_feats]
                        ).to(self.device)
                        self._kd_proj_opt = torch.optim.AdamW(
                            self._kd_projectors.parameters(), lr=1e-3, weight_decay=1e-4
                        )

                    imgs = batch["img"].to(device=self.device, dtype=self._kd_dtype)
                    if imgs.max() > 1.5:
                        imgs = imgs / 255.0
                    t_grid = _extract_patch_grid(self._teacher_dino, imgs)
                    kd_loss = compute_feature_kd_loss(
                        self._latest_feats, t_grid, self._kd_projectors
                    )
                    # Nhân batch_size để cùng thang đo với loss của Ultralytics (loss đã nhân batch_size)
                    bs = max(1, int(imgs.shape[0]))
                    n_terms = max(1, int(loss.numel()))
                    loss = loss + (kd_config.kd_weight * bs * kd_loss.to(loss.dtype)) / n_terms

                return loss, loss_items

            base_model.loss = kd_loss_wrapper

        def _capture_neck_features(self, module: Any, inputs: tuple[Any, ...]) -> None:
            if self.model.training and inputs and isinstance(inputs[0], (list, tuple)):
                self._latest_feats = list(inputs[0])

        def _setup_train(self, *args: Any, **kwargs: Any) -> None:
            super()._setup_train(*args, **kwargs)
            self._init_kd_components()

        def optimizer_step(self) -> None:
            if getattr(self, "_kd_proj_opt", None) is not None:
                scaler = getattr(self, "scaler", None)
                if scaler is not None and getattr(scaler, "is_enabled", lambda: False)():
                    scaler.unscale_(self._kd_proj_opt)
                torch.nn.utils.clip_grad_norm_(self._kd_projectors.parameters(), max_norm=10.0)
                self._kd_proj_opt.step()
                self._kd_proj_opt.zero_grad()
            super().optimizer_step()

    return KDSegmentationTrainer
