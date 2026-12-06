"""Quản lý thiết bị GPU, kiểu dữ liệu an toàn cho T4 và giải phóng VRAM."""

from __future__ import annotations

import gc
import logging
from typing import Any

logger = logging.getLogger(__name__)


def resolve_device(requested: str = "auto") -> str:
    """Xác định thiết bị PyTorch khả dụng: auto -> cuda > mps > cpu."""
    import torch

    req = requested.strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    if req.startswith("cuda"):
        if torch.cuda.is_available():
            return req
        logger.warning("Yêu cầu CUDA nhưng không khả dụng, chuyển về cpu.")
        return "cpu"

    if req == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        logger.warning("Yêu cầu MPS nhưng không khả dụng, chuyển về cpu.")
        return "cpu"

    return "cpu" if req != "cpu" else req


def safe_dtype(device: str, requested_dtype: str = "float16") -> Any:
    """Trả về torch.dtype an toàn cho phần cứng hiện tại.

    Lưu ý cho NVIDIA T4 (kiến trúc Turing SM 7.5):
    - T4 hỗ trợ tốt `float16` Tensor Cores nhưng KHÔNG có phần cứng gốc cho `bfloat16`.
    - Trên CPU/MPS luôn đưa `float16` về `float32`.
    """
    import torch

    dtype_map: dict[str, torch.dtype] = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    req = dtype_map.get(requested_dtype.lower(), torch.float32)

    if device.startswith("cuda"):
        if req == torch.bfloat16:
            major, _ = torch.cuda.get_device_capability(0)
            if major < 8:
                logger.warning(
                    "GPU compute capability < 8.0 (như T4 SM 7.5), chuyển bfloat16 -> float16."
                )
                return torch.float16
        return req

    if req in (torch.float16, torch.bfloat16):
        return torch.float32
    return req


def free_vram() -> None:
    """Ép thu gom rác Python và giải phóng bộ nhớ đệm CUDA giữa các pha."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except ImportError:
        pass


def inspect_gpu() -> dict[str, Any]:
    """Thu thập thông tin GPU hiện tại (tên GPU, VRAM, Compute Capability)."""
    info: dict[str, Any] = {"cuda_available": False}
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["device_name"] = props.name
            info["vram_total_mb"] = round(props.total_memory / (1024**2), 2)
            info["compute_capability"] = f"{props.major}.{props.minor}"
            info["cuda_version"] = torch.version.cuda
    except Exception as exc:
        info["error"] = str(exc)
    return info
