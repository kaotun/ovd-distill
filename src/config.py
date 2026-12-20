"""Cấu hình định kiểu (Typed Configs) và nạp YAML cho toàn bộ pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import yaml


class TaskType(str, Enum):
    SEGMENT = "segment"
    DETECT = "detect"


class SupervisionMode(str, Enum):
    """Chế độ giám sát pseudo-label cho các thí nghiệm Ablation (Phase 5)."""

    BASELINE = "e0_baseline"
    CONFIDENCE_FILTERED = "e1_confidence_filtered"
    CONFIDENCE_WEIGHTED = "e2_confidence_weighted"
    KD_SELF_TRAIN = "e3_kd_self_train"


@dataclass
class DatasetConfig:
    dataset_name: str = "ovcoco17_t4_upgraded"
    raw_images_dir: Path = Path("data/raw/images")
    test_images_dir: Path | None = None
    ground_truth_json: Path | None = None
    teacher_cache_dir: Path = Path("data/teacher_cache")
    processed_dir: Path = Path("data/processed")
    reports_dir: Path = Path("data/reports")
    max_images: int | None = 12000
    max_test_images: int | None = 5000
    max_empty_train_ratio: float | None = 0.15
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42

    def __post_init__(self) -> None:
        self.raw_images_dir = Path(self.raw_images_dir)
        if self.test_images_dir is not None:
            self.test_images_dir = Path(self.test_images_dir)
        self.teacher_cache_dir = Path(self.teacher_cache_dir)
        self.processed_dir = Path(self.processed_dir)
        self.reports_dir = Path(self.reports_dir)
        if self.ground_truth_json is not None:
            self.ground_truth_json = Path(self.ground_truth_json)
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Tổng tỷ lệ train/val/test phải bằng 1.0, hiện tại là {total:.4f}"
            )


@dataclass
class PromptConfig:
    prompt_version: str = "ovcoco17-v1.0"
    canonical_classes: list[str] = field(
        default_factory=lambda: [
            "airplane",
            "bus",
            "cat",
            "dog",
            "cow",
            "elephant",
            "umbrella",
            "tie",
            "snowboard",
            "skateboard",
            "cup",
            "knife",
            "cake",
            "couch",
            "keyboard",
            "sink",
            "scissors",
        ]
    )
    prompts: list[str] = field(
        default_factory=lambda: [
            "airplane",
            "bus",
            "cat",
            "dog",
            "cow",
            "elephant",
            "umbrella",
            "tie",
            "snowboard",
            "skateboard",
            "cup",
            "knife",
            "cake",
            "couch",
            "keyboard",
            "sink",
            "scissors",
        ]
    )
    synonym_map: dict[str, str] = field(default_factory=dict)


@dataclass
class FilterConfig:
    raw_dino_box_threshold: float = 0.25
    raw_dino_text_threshold: float = 0.25
    min_dino_score: float = 0.35
    min_sam2_iou_score: float = 0.70
    strict_min_dino_score: float = 0.45
    strict_min_sam2_iou_score: float = 0.80
    min_box_area: float = 100.0
    min_mask_area: int = 100
    max_boxes_per_image: int = 30
    nms_iou_threshold: float = 0.60
    polygon_epsilon_ratio: float = 0.002
    polygon_min_area: int = 100


@dataclass
class TeacherConfig:
    dino_model_id: str = "IDEA-Research/grounding-dino-base"
    dino_dtype: str = "float16"
    sam2_model_id: str = "facebook/sam2.1-hiera-large"
    sam2_dtype: str = "float16"
    sam2_box_chunk_size: int = 16
    chunk_save_size: int = 50
    device: str = "auto"


@dataclass
class StudentConfig:
    model: str = "yolo11m-seg.pt"
    task: TaskType | str = TaskType.SEGMENT
    epochs: int = 80
    imgsz: int = 640
    batch: int = 8
    workers: int = 2
    amp: bool = True
    patience: int = 20
    lr0: float = 0.01
    cache: bool = False
    export_formats: list[str] = field(default_factory=lambda: ["onnx"])
    train_kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.task, str):
            self.task = TaskType(self.task)


@dataclass
class KDConfig:
    """Cấu hình Cấp 3: Feature-level KD + Confidence Weighting + WBF Self-Training."""

    enabled: bool = True
    teacher_backbone: str = "facebook/dinov2-small"
    kd_weight: float = 0.25
    use_wbf_self_train: bool = True
    wbf_iou_thr: float = 0.55
    student_conf_thr: float = 0.45


@dataclass
class PipelineConfig:
    device: str = "auto"
    seed: int = 42
    output_dir: Path = Path("outputs")
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    prompts: PromptConfig = field(default_factory=PromptConfig)
    filter: FilterConfig = field(default_factory=FilterConfig)
    teacher: TeacherConfig = field(default_factory=TeacherConfig)
    student: StudentConfig = field(default_factory=StudentConfig)
    kd: KDConfig = field(default_factory=KDConfig)

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)

    @classmethod
    def from_yaml_dir(cls, configs_dir: str | Path) -> PipelineConfig:
        """Nạp toàn bộ cấu hình từ thư mục configs/ (dataset, prompts, filter, student)."""
        configs_dir = Path(configs_dir)

        dataset_raw = _load_yaml_if_exists(configs_dir / "dataset.yaml")
        prompts_raw = _load_yaml_if_exists(configs_dir / "prompts.yaml")
        filter_raw = _load_yaml_if_exists(configs_dir / "filter.yaml")
        student_all = _load_yaml_if_exists(configs_dir / "student.yaml")

        teacher_raw = dict(student_all.get("teacher", {}))
        student_raw = dict(student_all.get("student", {}))
        kd_raw = dict(student_all.get("kd", {}))

        device = student_all.get("device", "auto")
        seed = int(student_all.get("seed", dataset_raw.get("seed", 42)))
        output_dir = Path(student_all.get("output_dir", "outputs"))

        teacher_raw.setdefault("device", device)

        return cls(
            device=device,
            seed=seed,
            output_dir=output_dir,
            dataset=DatasetConfig(**dataset_raw),
            prompts=PromptConfig(**prompts_raw),
            filter=FilterConfig(**filter_raw),
            teacher=TeacherConfig(**teacher_raw),
            student=StudentConfig(**student_raw),
            kd=KDConfig(**kd_raw),
        )

    def to_dict(self) -> dict[str, Any]:
        """Chuyển đổi cấu hình sang dict JSON-serializable để lưu log tái lập."""
        return _serialize_dataclass(self)

    def save_snapshot(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return path


def _load_yaml_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    return dict(content) if content else {}


def _serialize_dataclass(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "__dataclass_fields__"):
        return {k: _serialize_dataclass(getattr(obj, k)) for k in obj.__dataclass_fields__}
    if isinstance(obj, list):
        return [_serialize_dataclass(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _serialize_dataclass(v) for k, v in obj.items()}
    return obj
