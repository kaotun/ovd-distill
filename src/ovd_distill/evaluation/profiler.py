"""Profiling hiệu năng trên phần cứng thực tế (Latency, FPS, Peak VRAM, Params, Size)."""

from __future__ import annotations

import csv
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from ovd_distill.utils.device import free_vram


@dataclass
class ModelProfile:
    model_name: str
    precision: str
    imgsz: int
    params_m: float
    size_mb: float
    latency_mean_ms: float
    latency_std_ms: float
    fps: float
    peak_vram_mb: float
    box_map50: float | None = None
    box_map50_95: float | None = None
    mask_map50: float | None = None
    mask_map50_95: float | None = None


def _measure_timings(
    fn: Callable[[], Any],
    warmup_runs: int = 10,
    timed_runs: int = 50,
) -> tuple[float, float, float]:
    """Đo độ trễ mean/std (ms) và Peak GPU VRAM (MB) với CUDA synchronize chuẩn xác."""
    import torch

    use_cuda = torch.cuda.is_available()
    for _ in range(warmup_runs):
        fn()
    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    latencies_ms: list[float] = []
    for _ in range(timed_runs):
        t0 = time.perf_counter()
        fn()
        if use_cuda:
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024**2) if use_cuda else 0.0
    )
    mean_ms = statistics.mean(latencies_ms)
    std_ms = statistics.stdev(latencies_ms) if len(latencies_ms) > 1 else 0.0
    return round(mean_ms, 2), round(std_ms, 2), round(peak_vram_mb, 2)


def profile_yolo_student(
    model_name: str,
    checkpoint_path: str | Path,
    sample_image: str | Path,
    imgsz: int = 512,
    device: str = "cuda",
    precision: str = "FP16",
    warmup_runs: int = 10,
    timed_runs: int = 50,
    box_map50: float | None = None,
    mask_map50: float | None = None,
    box_map50_95: float | None = None,
    mask_map50_95: float | None = None,
) -> ModelProfile:
    """Đo thông số tốc độ, VRAM, dung lượng và tham số cho Student (.pt, .onnx hoặc .engine)."""
    from ultralytics import YOLO

    ckpt = Path(checkpoint_path)
    size_mb = round(ckpt.stat().st_size / (1024**2), 2) if ckpt.exists() else 0.0
    is_exported = ckpt.suffix.lower() in {".onnx", ".engine"}
    yolo = YOLO(str(ckpt), task="segment") if is_exported else YOLO(str(ckpt))

    params_m = 0.0
    if not is_exported and hasattr(yolo, "model") and hasattr(yolo.model, "parameters"):
        params_m = round(sum(p.numel() for p in yolo.model.parameters()) / 1e6, 3)

    img_str = str(sample_image)
    try:
        mean_ms, std_ms, peak_vram = _measure_timings(
            lambda: yolo.predict(source=img_str, imgsz=imgsz, device=device, verbose=False),
            warmup_runs=warmup_runs,
            timed_runs=timed_runs,
        )
    finally:
        del yolo
        free_vram()
    fps = round(1000.0 / max(1e-6, mean_ms), 2)

    return ModelProfile(
        model_name=model_name,
        precision=precision,
        imgsz=imgsz,
        params_m=params_m,
        size_mb=size_mb,
        latency_mean_ms=mean_ms,
        latency_std_ms=std_ms,
        fps=fps,
        peak_vram_mb=peak_vram,
        box_map50=box_map50,
        box_map50_95=box_map50_95,
        mask_map50=mask_map50,
        mask_map50_95=mask_map50_95,
    )


def profile_teacher_pipeline(
    dino_model_id: str,
    sam2_model_id: str,
    sample_image: str | Path,
    prompts: list[str],
    device: str = "cuda",
    warmup_runs: int = 3,
    timed_runs: int = 15,
    box_map50: float | None = None,
    mask_map50: float | None = None,
    box_map50_95: float | None = None,
    mask_map50_95: float | None = None,
) -> ModelProfile:
    """Đo tổng thời gian & Peak VRAM tuần tự của Grounding DINO + SAM2."""
    from ovd_distill.teachers.grounding_dino import GroundingDINOTeacher
    from ovd_distill.teachers.sam2 import SAM2Teacher

    with Image.open(sample_image) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size

    dino = GroundingDINOTeacher(model_id=dino_model_id, device=device, dtype="float16")
    dino.load()
    dino_params = sum(p.numel() for p in dino.model.parameters()) / 1e6
    dino_ms, dino_std, dino_vram = _measure_timings(
        lambda: dino.predict(rgb, prompts), warmup_runs=warmup_runs, timed_runs=timed_runs
    )
    sample_pred = dino.predict(rgb, prompts)
    boxes = (
        sample_pred.boxes
        if len(sample_pred.boxes) > 0
        else np.array([[0.0, 0.0, float(w) * 0.5, float(h) * 0.5]], dtype=np.float32)
    )
    dino.unload()
    free_vram()

    sam2 = SAM2Teacher(model_id=sam2_model_id, device=device, dtype="float16")
    sam2.load()
    sam2_params = sum(p.numel() for p in sam2.model.parameters()) / 1e6
    sam2_ms, sam2_std, sam2_vram = _measure_timings(
        lambda: sam2.predict(rgb, boxes), warmup_runs=warmup_runs, timed_runs=timed_runs
    )
    sam2.unload()
    free_vram()

    total_ms = round(dino_ms + sam2_ms, 2)
    total_std = round((dino_std**2 + sam2_std**2) ** 0.5, 2)
    return ModelProfile(
        model_name="Teacher (Grounding DINO + SAM2)",
        precision="FP32/FP16 autocast",
        imgsz=max(w, h),
        params_m=round(dino_params + sam2_params, 2),
        size_mb=0.0,  # Tải từ HuggingFace Hub
        latency_mean_ms=total_ms,
        latency_std_ms=total_std,
        fps=round(1000.0 / max(1e-6, total_ms), 2),
        peak_vram_mb=max(dino_vram, sam2_vram),
        box_map50=box_map50,
        box_map50_95=box_map50_95,
        mask_map50=mask_map50,
        mask_map50_95=mask_map50_95,
    )


def save_comparison_table(profiles: list[ModelProfile], out_csv: str | Path) -> Path:
    """Lưu bảng so sánh Teacher vs Student ra CSV."""
    path = Path(out_csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not profiles:
        return path
    rows = [asdict(p) for p in profiles]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path
