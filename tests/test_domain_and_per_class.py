"""Kiểm thử chuyển đổi Human GT đa định dạng (COCO / VOC XML / YOLO TXT), preset PPE và Per-Class AP."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import yaml

from ovd_distill.config import PromptConfig, StudentConfig
from ovd_distill.data.label_mapper import LabelMapper
from ovd_distill.evaluation.coco_metrics import save_per_class_metrics_csv
from ovd_distill.evaluation.domain_gt import build_aligned_domain_gt_for_test
from ovd_distill.students.yolo import YOLOStudent


def _load_ppe_prompt_config() -> PromptConfig:
    preset_path = Path(__file__).resolve().parents[1] / "configs" / "presets" / "prompts_ppe.yaml"
    raw = yaml.safe_load(preset_path.read_text(encoding="utf-8"))
    return PromptConfig(**raw)


def test_ppe_preset_label_mapper_accepts_targets_and_rejects_negatives() -> None:
    cfg = _load_ppe_prompt_config()
    mapper = LabelMapper(cfg)

    assert mapper.map_label("Hardhat").canonical_name == "helmet"
    assert mapper.map_label("hard hat").canonical_name == "helmet"
    assert mapper.map_label("helmet").canonical_name == "helmet"
    assert mapper.map_label("Safety Vest").canonical_name == "safety_vest"
    assert mapper.map_label("reflective vest").canonical_name == "safety_vest"

    # Tuyệt đối từ chối các nhãn âm tính hoặc nhãn ngoài mục tiêu trong các bộ dữ liệu PPE công khai
    assert mapper.map_label("NO-Hardhat") is None
    assert mapper.map_label("NO-Safety Vest") is None
    assert mapper.map_label("no helmet") is None
    assert mapper.map_label("Person") is None
    assert mapper.map_label("head") is None


def test_domain_gt_from_pascal_voc_xml(tmp_path: Path) -> None:
    ds_root = tmp_path / "voc_ppe"
    img_dir = ds_root / "images"
    ann_dir = ds_root / "annotations"
    img_dir.mkdir(parents=True)
    ann_dir.mkdir(parents=True)

    img_p = img_dir / "worker_01.jpg"
    cv2.imwrite(str(img_p), np.zeros((100, 120, 3), dtype=np.uint8))

    xml_content = """<annotation>
        <object>
            <name>helmet</name>
            <bndbox><xmin>10</xmin><ymin>15</ymin><xmax>50</xmax><ymax>55</ymax></bndbox>
        </object>
        <object>
            <name>head</name>
            <bndbox><xmin>60</xmin><ymin>15</ymin><xmax>90</xmax><ymax>55</ymax></bndbox>
        </object>
    </annotation>"""
    (ann_dir / "worker_01.xml").write_text(xml_content, encoding="utf-8")

    out_json, summary = build_aligned_domain_gt_for_test(
        dataset_root=ds_root,
        test_images_dir=img_dir,
        test_image_id_map={"worker_01.jpg": 7},
        prompt_config=_load_ppe_prompt_config(),
        out_path=tmp_path / "aligned_voc.json",
    )
    assert summary["detected_format"] == "pascal_voc_xml"
    assert summary["num_gt_annotations"] == 1
    assert summary["gt_counts_by_class"] == {"helmet": 1, "safety_vest": 0}

    coco = json.loads(out_json.read_text(encoding="utf-8"))
    assert coco["annotations"][0]["image_id"] == 7
    assert coco["annotations"][0]["category_id"] == 0
    assert coco["annotations"][0]["bbox"] == [10.0, 15.0, 40.0, 40.0]


def test_domain_gt_from_yolo_txt_and_data_yaml(tmp_path: Path) -> None:
    ds_root = tmp_path / "roboflow_ppe"
    img_dir = ds_root / "test" / "images"
    lbl_dir = ds_root / "test" / "labels"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    img_p = img_dir / "site_01.jpg"
    cv2.imwrite(str(img_p), np.zeros((100, 200, 3), dtype=np.uint8))

    (ds_root / "data.yaml").write_text(
        yaml.safe_dump({"names": ["Hardhat", "NO-Hardhat", "Person", "Safety Vest"]}),
        encoding="utf-8",
    )
    # 0=Hardhat (giữ), 1=NO-Hardhat (loại), 3=Safety Vest (giữ)
    (lbl_dir / "site_01.txt").write_text(
        "0 0.5 0.5 0.2 0.4\n1 0.2 0.2 0.1 0.1\n3 0.5 0.8 0.3 0.2\n",
        encoding="utf-8",
    )

    out_json, summary = build_aligned_domain_gt_for_test(
        dataset_root=ds_root,
        test_images_dir=img_dir,
        test_image_id_map={"site_01.jpg": 3},
        prompt_config=_load_ppe_prompt_config(),
        out_path=tmp_path / "aligned_yolo.json",
    )
    assert summary["detected_format"] == "yolo_txt"
    assert summary["num_gt_annotations"] == 2
    assert summary["gt_counts_by_class"] == {"helmet": 1, "safety_vest": 1}

    coco = json.loads(out_json.read_text(encoding="utf-8"))
    assert [a["category_id"] for a in coco["annotations"]] == [0, 1]
    assert coco["annotations"][0]["bbox"] == [80.0, 30.0, 40.0, 40.0]


def test_save_per_class_metrics_csv_and_yolo_export_fp16(tmp_path: Path) -> None:
    box_rows = [{"class_id": 0, "class_name": "helmet", "gt_instances": 12, "AP50": 0.75, "AP50_95": 0.52}]
    seg_rows = [{"class_id": 0, "class_name": "helmet", "gt_instances": 12, "AP50": 0.73, "AP50_95": 0.49}]
    csv_path = save_per_class_metrics_csv(box_rows, seg_rows, tmp_path / "per_class.csv")
    text = csv_path.read_text(encoding="utf-8")
    assert "helmet,12,0.75,0.52,0.73,0.49" in text

    # 1. Trên CUDA có TensorRT: chỉ trả về key 'engine' để không kích hoạt ONNXRuntime cùng tiến trình với TensorRT
    dummy_onnx = tmp_path / "raw.onnx"
    dummy_onnx.write_bytes(b"onnx")
    dummy_engine = tmp_path / "raw.engine"
    dummy_engine.write_bytes(b"trt")

    student = YOLOStudent(StudentConfig(imgsz=640), device="cuda")
    mock_model = MagicMock()
    mock_model.export.side_effect = [str(dummy_engine), str(dummy_onnx)]
    student._model = mock_model

    artifacts = student.export_deployment_artifacts(tmp_path / "deploy", prefix="e3", try_tensorrt=True)
    assert list(artifacts.keys()) == ["engine"]
    assert artifacts["engine"].name == "e3_fp16.engine"
    assert (tmp_path / "deploy" / "e3.onnx").exists()
    first_call_kwargs = mock_model.export.call_args_list[0].kwargs
    assert first_call_kwargs["format"] == "engine" and first_call_kwargs["half"] is True

    # 2. Khi tắt try_tensorrt: fallback sạch sang ONNX chuẩn (không bật half=True)
    artifacts_onnx = student.export_deployment_artifacts(tmp_path / "deploy2", prefix="e3", try_tensorrt=False)
    assert list(artifacts_onnx.keys()) == ["onnx"]
    assert artifacts_onnx["onnx"].name == "e3.onnx"
    second_call_kwargs = mock_model.export.call_args_list[1].kwargs
    assert second_call_kwargs["format"] == "onnx" and "half" not in second_call_kwargs
