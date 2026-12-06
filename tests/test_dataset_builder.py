"""Kiểm thử chia tập không rò rỉ và dựng dataset hoàn chỉnh từ cache mẫu."""

import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from ovd_distill.config import DatasetConfig, FilterConfig, PipelineConfig, PromptConfig, SupervisionMode
from ovd_distill.data.converter import mask_to_rle
from ovd_distill.data.dataset_builder import build_student_dataset, split_images_no_leakage
from ovd_distill.distillation.confidence_supervision import ConfidenceSupervisionRunner


def test_split_images_no_leakage_by_group() -> None:
    paths = [
        Path("seqA_01.jpg"),
        Path("seqA_02.jpg"),
        Path("seqB_01.jpg"),
        Path("seqC_01.jpg"),
        Path("seqD_01.jpg"),
        Path("seqE_01.jpg"),
    ]
    splits = split_images_no_leakage(
        paths,
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
        group_fn=lambda p: p.stem.split("_")[0],
    )

    # Hai khung hình thuộc cùng seqA phải nằm trong cùng 1 tập
    seq_a_splits = [
        name for name, items in splits.items() if any("seqA" in p.name for p in items)
    ]
    assert len(seq_a_splits) == 1
    assert sum(len(v) for v in splits.values()) == len(paths)


def test_build_student_dataset_end_to_end(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_images"
    cache_dir = tmp_path / "teacher_cache"
    sam2_dir = cache_dir / "sam2"
    raw_dir.mkdir(parents=True)
    sam2_dir.mkdir(parents=True)

    for i in range(6):
        img = np.zeros((128, 128, 3), dtype=np.uint8)
        img[20:80, 20:80] = (0, 255, 0)
        img_path = raw_dir / f"sample_{i:02d}.jpg"
        cv2.imwrite(str(img_path), img)

        mask = np.zeros((128, 128), dtype=bool)
        mask[20:80, 20:80] = True
        rec = {
            "image_name": img_path.name,
            "image_stem": img_path.stem,
            "width": 128,
            "height": 128,
            "boxes": [[20.0, 20.0, 80.0, 80.0]],
            "dino_scores": [0.88],
            "labels": ["car"],
            "sam2_iou_scores": [0.91],
            "masks_rle": [mask_to_rle(mask)],
        }
        (sam2_dir / f"{img_path.stem}.json").write_text(json.dumps(rec), encoding="utf-8")

    cfg = PipelineConfig(
        output_dir=tmp_path / "outputs",
        dataset=DatasetConfig(
            raw_images_dir=raw_dir,
            teacher_cache_dir=cache_dir,
            processed_dir=tmp_path / "processed",
            reports_dir=tmp_path / "reports",
            max_images=None,
        ),
        prompts=PromptConfig(canonical_classes=["car"], prompts=["car"], synonym_map={"car": "car"}),
        filter=FilterConfig(),
    )

    info = build_student_dataset(cfg, mode=SupervisionMode.BASELINE, save_previews=True)
    data_yaml = yaml.safe_load(Path(info["data_yaml"]).read_text(encoding="utf-8"))

    assert data_yaml["names"] == {0: "car"}
    assert Path(info["coco_annotations"]["train"]).exists()
    assert Path(info["coco_annotations"]["val"]).exists()
    assert Path(info["coco_annotations"]["test"]).exists()
    assert (tmp_path / "reports" / "e0_baseline_filtering_report.csv").exists()

    # Kiểm tra chế độ E2 (CONFIDENCE_WEIGHTED): mọi dòng trong train_weighted.txt phải tồn tại thật
    info_e2 = build_student_dataset(cfg, mode=SupervisionMode.CONFIDENCE_WEIGHTED, save_previews=False)
    e2_yaml = yaml.safe_load(Path(info_e2["data_yaml"]).read_text(encoding="utf-8"))
    assert e2_yaml["train"] == "train_weighted.txt"
    weighted_lines = (Path(info_e2["dataset_root"]) / "train_weighted.txt").read_text(encoding="utf-8").splitlines()
    assert len(weighted_lines) > 0
    assert all(Path(line).exists() for line in weighted_lines)
    assert Path(info_e2["train_image_scores"]).exists()


def test_separate_test_dir_and_empty_image_capping(tmp_path: Path) -> None:
    train_dir = tmp_path / "train2017"
    test_dir = tmp_path / "val2017"
    cache_dir = tmp_path / "teacher_cache"
    sam2_dir = cache_dir / "sam2"
    train_dir.mkdir(parents=True)
    test_dir.mkdir(parents=True)
    sam2_dir.mkdir(parents=True)

    # 6 ảnh train có nhãn + 10 ảnh train rỗng nhãn -> với max_empty_train_ratio=0.5 số ảnh rỗng bị cắt giảm mạnh
    for i in range(16):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        p = train_dir / f"tr_{i:02d}.jpg"
        cv2.imwrite(str(p), img)
        if i < 6:
            mask = np.zeros((100, 100), dtype=bool)
            mask[10:70, 10:70] = True
            rec = {
                "image_name": p.name,
                "image_stem": p.stem,
                "width": 100,
                "height": 100,
                "boxes": [[10.0, 10.0, 70.0, 70.0]],
                "dino_scores": [0.85],
                "labels": ["car"],
                "sam2_iou_scores": [0.90],
                "masks_rle": [mask_to_rle(mask)],
            }
            (sam2_dir / f"{p.stem}.json").write_text(json.dumps(rec), encoding="utf-8")

    for j in range(3):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.imwrite(str(test_dir / f"te_{j:02d}.jpg"), img)

    cfg = PipelineConfig(
        output_dir=tmp_path / "outputs",
        dataset=DatasetConfig(
            raw_images_dir=train_dir,
            test_images_dir=test_dir,
            teacher_cache_dir=cache_dir,
            processed_dir=tmp_path / "processed",
            reports_dir=tmp_path / "reports",
            max_empty_train_ratio=0.5,
        ),
        prompts=PromptConfig(canonical_classes=["car"], prompts=["car"], synonym_map={"car": "car"}),
        filter=FilterConfig(),
    )

    info = build_student_dataset(cfg, mode=SupervisionMode.BASELINE, save_previews=False)
    test_imgs_out = list((Path(info["dataset_root"]) / "test" / "images").iterdir())
    train_imgs_out = list((Path(info["dataset_root"]) / "train" / "images").iterdir())
    pos_in_train = sum(1 for p in train_imgs_out if int(p.stem.split("_")[1]) < 6)
    empty_in_train = len(train_imgs_out) - pos_in_train
    assert len(test_imgs_out) == 3
    assert pos_in_train > 0
    assert empty_in_train <= int(round(pos_in_train * 0.5))


def test_ablation_skips_existing_checkpoints(tmp_path: Path) -> None:
    cfg = PipelineConfig(output_dir=tmp_path / "outputs")
    ckpt_dir = cfg.output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    e0_ckpt = ckpt_dir / "student_e0_baseline.pt"
    e0_ckpt.write_bytes(b"dummy")

    runner = ConfidenceSupervisionRunner(cfg, device="cpu")
    res = runner.run_ablation(modes=(SupervisionMode.BASELINE,), skip_existing=True)
    assert res["e0_baseline"]["skipped_existing"] is True
    assert Path(res["e0_baseline"]["checkpoint"]) == e0_ckpt


def test_precompute_student_wbf_predictions_batch(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from ovd_distill.data.dataset_builder import _augment_train_with_student_wbf, _precompute_student_wbf_predictions

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def cpu(self):
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

        def astype(self, dtype):
            return _FakeTensor(self._arr.astype(dtype))

    class _FakeBoxes:
        def __init__(self, xyxy, conf, cls):
            self.xyxy = xyxy
            self.conf = conf
            self.cls = cls

        def __len__(self) -> int:
            return len(self.conf.numpy())

    class _FakeYOLO:
        def __init__(self) -> None:
            self.calls: list[tuple[int, int]] = []

        def predict(self, source, imgsz, conf, batch, stream, verbose, **kwargs):
            assert isinstance(source, list)
            assert stream is True
            assert len(source) == batch
            self.calls.append((batch, len(source)))
            if len(source) > 4:
                raise RuntimeError("CUDA out of memory")
            for _ in source:
                poly = np.array([[10.0, 10.0], [70.0, 10.0], [70.0, 70.0], [10.0, 70.0]], dtype=np.float32)
                yield SimpleNamespace(
                    orig_shape=(128, 128),
                    boxes=_FakeBoxes(
                        xyxy=_FakeTensor(np.array([[10.0, 10.0, 70.0, 70.0]], dtype=np.float32)),
                        conf=_FakeTensor(np.array([0.82], dtype=np.float32)),
                        cls=_FakeTensor(np.array([0], dtype=np.float32)),
                    ),
                    masks=SimpleNamespace(xy=[poly]),
                )

    img_paths = []
    for idx in range(6):
        img_p = tmp_path / f"sample_{idx}.jpg"
        cv2.imwrite(str(img_p), np.zeros((128, 128, 3), dtype=np.uint8))
        img_paths.append(img_p)

    fake = _FakeYOLO()
    preds = _precompute_student_wbf_predictions(img_paths, fake, imgsz=640, batch_size=8)
    assert fake.calls == [(6, 6), (4, 4), (2, 2)]
    assert len(preds) == 6

    updated = _augment_train_with_student_wbf(
        img_path=img_paths[0],
        teacher_instances=[],
        student_model=None,
        class_names=["car"],
        imgsz=640,
        wbf_iou_thr=0.55,
        student_conf_thr=0.45,
        precomputed_pred=preds["sample_0.jpg"],
    )
    assert len(updated) == 1
    assert updated[0].canonical_class == "car"
