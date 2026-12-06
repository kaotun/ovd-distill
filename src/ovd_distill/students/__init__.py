"""Các mô hình Student gọn nhẹ."""

from ovd_distill.students.base import BaseStudent
from ovd_distill.students.yolo import YOLOStudent

__all__ = ["BaseStudent", "YOLOStudent"]
