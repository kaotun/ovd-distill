"""YOLO Student (YOLOv8n-seg) tối ưu cho GPU T4 16 GB với tự động giảm batch khi OOM."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ovd_distill.config import StudentConfig, TaskType
from ovd_distill.students.base import BaseStudent
from ovd_distill.utils.device import free_vram

logger = logging.getLogger(__name__)


class YOLOStudent(BaseStudent):
    """Wrapper cho Ultralytics YOLOv8-seg hỗ trợ train, predict và export ONNX."""

    def __init__(self, config: StudentConfig, device: str = "auto") -> None:
        super().__init__(config, device=device)
        self._model: Any = None
        self.best_checkpoint: Path | None = None

    def unload(self) -> None:
        """Giải phóng model YOLO và bộ nhớ đệm trainer/predictor khỏi VRAM."""
        if self._model is not None:
            for attr in ("trainer", "predictor"):
                if hasattr(self._model, attr):
                    setattr(self._model, attr, None)
            self._model = None
        free_vram()

    def load(self, weights: str | Path | None = None) -> None:
        from ultralytics import YOLO

        weight_path = str(weights or self.config.model)
        task_str = "segment" if self.config.task == TaskType.SEGMENT else "detect"
        logger.info("Đang nạp YOLO Student (%s, task=%s)", weight_path, task_str)
        self._model = YOLO(weight_path, task=task_str)

    def train(
        self,
        data_yaml: str | Path,
        project: str | Path,
        name: str = "baseline",
        use_kd: bool = False,
        kd_config: Any | None = None,
        train_scores_path: str | Path | None = None,
    ) -> Path:
        if self._model is None:
            self.load()

        trainer_cls = None
        if use_kd and kd_config is not None and getattr(kd_config, "enabled", False):
            from ovd_distill.distillation.kd_trainer import build_kd_segmentation_trainer_class

            trainer_cls = build_kd_segmentation_trainer_class(
                kd_config=kd_config,
                train_scores_path=train_scores_path,
            )
            logger.info(
                "Kích hoạt KDSegmentationTrainer (teacher=%s, kd_weight=%.2f)",
                kd_config.teacher_backbone,
                kd_config.kd_weight,
            )

        batch = self.config.batch
        last_error: Exception | None = None

        # Tự động hạ batch size (ví dụ 8 -> 4 -> 2 -> 1) nếu gặp CUDA OOM trên T4
        while batch >= 1:
            train_args: dict[str, Any] = {
                "data": str(data_yaml),
                "epochs": self.config.epochs,
                "imgsz": self.config.imgsz,
                "batch": batch,
                "workers": self.config.workers,
                "device": self.device,
                "amp": self.config.amp,
                "patience": self.config.patience,
                "lr0": self.config.lr0,
                "cache": self.config.cache,
                "project": str(Path(project).resolve()),
                "name": name,
                "exist_ok": True,
            }
            if trainer_cls is not None:
                train_args["trainer"] = trainer_cls
            train_args.update(self.config.train_kwargs)

            try:
                logger.info(
                    "Bắt đầu huấn luyện %s | epochs=%d | imgsz=%d | batch=%d | amp=%s",
                    self.config.model,
                    self.config.epochs,
                    self.config.imgsz,
                    batch,
                    self.config.amp,
                )
                results = self._model.train(**train_args)
                save_dir = Path(getattr(results, "save_dir", Path(project) / name))
                best_pt = save_dir / "weights" / "best.pt"
                if not best_pt.exists():
                    best_pt = save_dir / "weights" / "last.pt"
                self.best_checkpoint = best_pt
                return best_pt
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and batch > 1:
                    logger.warning(
                        "CUDA Out of Memory với batch=%d! Giải phóng VRAM và thử batch=%d.",
                        batch,
                        batch // 2,
                    )
                    self.unload()
                    self.load()
                    batch = max(1, batch // 2)
                    last_error = exc
                    continue
                raise

        raise RuntimeError(f"Huấn luyện thất bại ngay cả ở batch=1: {last_error}")

    def predict(self, source: str | Path, **kwargs: Any) -> Any:
        if self._model is None:
            raise RuntimeError("Chưa nạp model. Hãy gọi .load() trước.")
        return self._model.predict(
            source=str(source),
            device=self.device,
            imgsz=self.config.imgsz,
            verbose=False,
            **kwargs,
        )

    def export(self, fmt: str = "onnx", **kwargs: Any) -> Path:
        if self._model is None:
            raise RuntimeError("Chưa nạp model. Hãy gọi .load() trước.")
        is_cuda = str(self.device).startswith("cuda")
        export_kwargs: dict[str, Any] = {
            "format": fmt,
            "imgsz": self.config.imgsz,
        }
        if fmt == "onnx":
            # Giữ I/O chuẩn FP32 cho ONNX để tương thích an toàn cả CPUExecutionProvider lẫn CUDAExecutionProvider
            export_kwargs["simplify"] = True
        elif fmt == "engine":
            export_kwargs["half"] = is_cuda
            export_kwargs["workspace"] = 4
        if is_cuda:
            export_kwargs["device"] = 0
        export_kwargs.update(kwargs)
        out = self._model.export(**export_kwargs)
        return Path(out)

    def export_deployment_artifacts(
        self,
        out_dir: str | Path,
        prefix: str = "student_best",
        try_tensorrt: bool = True,
    ) -> dict[str, Path]:
        """Ưu tiên xuất TensorRT FP16 (.engine trên GPU T4); fallback sang ONNX nếu không có TensorRT.

        Lưu ý quan trọng trên container CUDA 13 (Kaggle): không nạp đồng thời `onnxruntime-gpu` (CUDA 12)
        và `tensorrt` (CUDA 13) trong cùng một tiến trình Python để tránh xung đột thư viện C++ gây sập Kernel.
        """
        import shutil

        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        is_cuda = str(self.device).startswith("cuda")

        # 1. Trên GPU CUDA: biên dịch trực tiếp TensorRT FP16 (.engine) chạy trên nhân Tensor Core
        if try_tensorrt and is_cuda:
            try:
                engine_raw = self.export(fmt="engine", half=True, workspace=4)
                engine_dst = target_dir / f"{prefix}_fp16.engine"
                if engine_raw.resolve() != engine_dst.resolve():
                    shutil.copy2(engine_raw, engine_dst)
                # Lưu kèm file .onnx trung gian do TensorRT sinh ra (chỉ lưu đĩa, không nạp ORT)
                inter_onnx = engine_raw.with_suffix(".onnx")
                onnx_dst = target_dir / f"{prefix}.onnx"
                if inter_onnx.exists() and inter_onnx.resolve() != onnx_dst.resolve():
                    shutil.copy2(inter_onnx, onnx_dst)
                return {"engine": engine_dst}
            except Exception as exc:
                logger.warning("Bỏ qua TensorRT (.engine), chuyển sang xuất ONNX chuẩn: %s", exc)
            finally:
                free_vram()

        # 2. Fallback: xuất ONNX chuẩn đa nền tảng khi không có GPU TensorRT
        onnx_raw = self.export(fmt="onnx")
        onnx_dst = target_dir / f"{prefix}.onnx"
        if onnx_raw.resolve() != onnx_dst.resolve():
            shutil.copy2(onnx_raw, onnx_dst)
        return {"onnx": onnx_dst}
