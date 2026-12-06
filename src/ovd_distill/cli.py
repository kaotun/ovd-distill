"""Giao diện dòng lệnh (CLI) cho dự án ovd-distill."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from ovd_distill.config import PipelineConfig, SupervisionMode
from ovd_distill.pipeline import DistillationPipeline
from ovd_distill.utils.device import inspect_gpu
from ovd_distill.utils.logging import setup_logging
from ovd_distill.utils.reproducibility import get_environment_info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ovd-distill",
        description="Open-Vocabulary Teacher Distillation (Grounding DINO + SAM2 -> YOLOv8n-seg).",
    )
    parser.add_argument(
        "--configs-dir",
        type=Path,
        default=Path("configs"),
        help="Thư mục chứa dataset.yaml, prompts.yaml, filter.yaml, student.yaml.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Bật log chi tiết DEBUG.")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="Kiểm tra GPU (T4 VRAM) và phiên bản các thư viện.")
    sub.add_parser("annotate", help="Phase 1: Chạy Grounding DINO -> SAM2 tuần tự và cache kết quả.")

    p_prep = sub.add_parser("prepare", help="Phase 2-3: Lọc pseudo-label và xuất dataset YOLO + COCO.")
    p_prep.add_argument(
        "--mode",
        default=SupervisionMode.BASELINE.value,
        choices=[m.value for m in SupervisionMode],
    )

    p_train = sub.add_parser("train", help="Phase 4: Huấn luyện Student YOLO từ file data.yaml.")
    p_train.add_argument("--data-yaml", type=Path, required=True)
    p_train.add_argument("--name", default="e0_baseline")

    sub.add_parser("ablate", help="Phase 5: Chạy đối chứng E0 (Baseline) vs E1 (Confidence-filtered).")

    p_run = sub.add_parser("run", help="Chạy toàn bộ pipeline end-to-end.")
    p_run.add_argument("--skip-annotation", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(level=logging.DEBUG if args.verbose else logging.INFO)

    if args.command == "info":
        payload = {"gpu": inspect_gpu(), "env": get_environment_info()}
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    cfg = PipelineConfig.from_yaml_dir(args.configs_dir)
    pipeline = DistillationPipeline(cfg)

    if args.command == "annotate":
        out = pipeline.annotate_only()
        print(f"Đã hoàn tất Teacher cache tại: {out}")
    elif args.command == "prepare":
        info = pipeline.prepare_dataset(mode=SupervisionMode(args.mode))
        print(f"Đã xuất dataset tại: {info['data_yaml']}")
    elif args.command == "train":
        ckpt = pipeline.train_only(args.data_yaml, run_name=args.name)
        print(f"Đã lưu checkpoint tốt nhất tại: {ckpt}")
    elif args.command == "ablate":
        res = pipeline.run_ablation()
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.command == "run":
        res = pipeline.run(skip_annotation=args.skip_annotation)
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
