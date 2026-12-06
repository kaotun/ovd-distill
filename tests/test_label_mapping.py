"""Kiểm thử ánh xạ taxonomy chặt chẽ: không bao giờ gán nhãn lạ về class 0."""

import pytest

from ovd_distill.config import PromptConfig
from ovd_distill.data.label_mapper import LabelMapper


def test_synonym_and_canonical_mapping() -> None:
    cfg = PromptConfig(
        canonical_classes=["person", "car"],
        prompts=["person", "automobile", "car"],
        synonym_map={"automobile": "car", "pedestrian": "person"},
    )
    mapper = LabelMapper(cfg)

    m1 = mapper.map_label("Automobile.")
    assert m1 is not None
    assert m1.canonical_name == "car"
    assert m1.class_id == 1

    m2 = mapper.map_label("a pedestrian")
    assert m2 is not None
    assert m2.canonical_name == "person"
    assert m2.class_id == 0

    # Grounding DINO ghép 2 từ đồng nghĩa cùng 1 lớp -> chấp nhận
    m3 = mapper.map_label("person pedestrian")
    assert m3 is not None
    assert m3.canonical_name == "person"
    assert m3.class_id == 0

    # Grounding DINO ghép 2 lớp khác nhau -> phải từ chối vì nhập nhằng
    assert mapper.map_label("car pedestrian") is None


def test_unmapped_label_is_rejected_and_tracked() -> None:
    cfg = PromptConfig(
        canonical_classes=["person", "car"],
        prompts=["person", "car"],
        synonym_map={"car": "car"},
    )
    mapper = LabelMapper(cfg)

    assert mapper.map_label("banana") is None
    assert mapper.map_label("  ") is None
    report = mapper.get_unmapped_report()
    assert report["banana"] == 1
    assert report["<empty>"] == 1


def test_invalid_synonym_target_raises() -> None:
    cfg = PromptConfig(
        canonical_classes=["person"],
        synonym_map={"truck": "vehicle"},
    )
    with pytest.raises(ValueError, match="canonical_classes"):
        LabelMapper(cfg)
