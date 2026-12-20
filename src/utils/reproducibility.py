"""Cố định seed và ghi log phiên bản môi trường để đảm bảo tái lập."""

from __future__ import annotations

import importlib.metadata
import platform
import random
from typing import Any

import numpy as np


def set_seed(seed: int = 42) -> None:
    """Cố định seed cho random, numpy và PyTorch (CPU + CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_environment_info() -> dict[str, Any]:
    """Lấy phiên bản Python, OS và các gói thư viện cốt lõi."""
    packages = [
        "torch",
        "torchvision",
        "transformers",
        "ultralytics",
        "opencv-python",
        "opencv-python-headless",
        "Pillow",
        "numpy",
        "pyyaml",
        "pycocotools",
        "onnx",
        "onnxruntime-gpu",
    ]
    versions: dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions,
    }
