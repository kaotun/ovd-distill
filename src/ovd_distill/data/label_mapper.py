"""Ánh xạ nhãn text thô của Open-Vocabulary Teacher sang tập lớp chuẩn (canonical classes)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from ovd_distill.config import PromptConfig


@dataclass(frozen=True)
class MappedLabel:
    class_id: int
    canonical_name: str
    raw_label: str


class LabelMapper:
    """Ánh xạ chặt chẽ text label -> canonical class ID.

    Mọi nhãn không có trong từ điển ánh xạ sẽ trả về None và được thống kê
    trong `unmapped_counts` để đưa vào báo cáo lọc, tuyệt đối không gán về class 0.
    """

    def __init__(self, prompt_config: PromptConfig) -> None:
        self.canonical_classes = list(prompt_config.canonical_classes)
        self.class_to_id: dict[str, int] = {
            name.strip().lower(): idx for idx, name in enumerate(self.canonical_classes)
        }
        self.synonym_map: dict[str, str] = {}
        for raw_key, canonical_val in prompt_config.synonym_map.items():
            norm_key = self._normalize_text(raw_key)
            norm_val = self._normalize_text(canonical_val)
            if norm_val not in self.class_to_id:
                raise ValueError(
                    f"Ánh xạ lỗi: '{raw_key}' -> '{canonical_val}' không nằm trong canonical_classes."
                )
            self.synonym_map[norm_key] = self.canonical_classes[self.class_to_id[norm_val]]

        # Đảm bảo mỗi canonical class luôn tự ánh xạ được về chính nó
        for name in self.canonical_classes:
            norm = self._normalize_text(name)
            self.synonym_map.setdefault(norm, name)

        self.unmapped_counts: Counter[str] = Counter()

    @staticmethod
    def _normalize_text(text: str) -> str:
        return " ".join(text.strip().lower().rstrip(".").split())

    def map_label(self, raw_label: str) -> MappedLabel | None:
        """Ánh xạ một nhãn thô từ Teacher. Trả về None nếu không thuộc taxonomy."""
        norm = self._normalize_text(raw_label)
        if not norm:
            self.unmapped_counts["<empty>"] += 1
            return None

        canonical = self.synonym_map.get(norm)
        if canonical is None:
            # Trường hợp Grounding DINO thêm tiền tố "a "/"an "
            stripped = norm.removeprefix("a ").removeprefix("an ").strip()
            canonical = self.synonym_map.get(stripped)

            # Trường hợp Grounding DINO ghép nhiều token đồng nghĩa (vd: "person pedestrian", "car automobile").
            # Chỉ chấp nhận khi TẤT CẢ token đều nằm trong synonym_map và cùng trỏ về 1 lớp chuẩn duy nhất.
            if canonical is None and " " in stripped:
                tokens = [t for t in stripped.split() if t not in {"a", "an", "the"}]
                if tokens and all(t in self.synonym_map for t in tokens):
                    mapped_targets = {self.synonym_map[t] for t in tokens}
                    if len(mapped_targets) == 1:
                        canonical = next(iter(mapped_targets))

        if canonical is None:
            self.unmapped_counts[norm] += 1
            return None

        cid = self.class_to_id[canonical.lower()]
        return MappedLabel(class_id=cid, canonical_name=canonical, raw_label=raw_label)

    def get_unmapped_report(self) -> dict[str, int]:
        return dict(self.unmapped_counts.most_common())
