# OVD-Distill: Zero-Label Instance Segmentation via Open-Vocabulary Distillation

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Target GPU](https://img.shields.io/badge/GPU-NVIDIA%20T4%2016GB-green.svg)](#system-architecture)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#license)

**OVD-Distill** compresses an open-vocabulary foundation pipeline (`Grounding DINO + SAM2.1-large`) into a real-time **`YOLO11m-seg`** student using **zero human training labels**, engineered to run end-to-end within a single **NVIDIA T4 (16 GB VRAM)** and deploy at **80–86 FPS** with **TensorRT FP16**.

---

## System Architecture

```mermaid
flowchart LR
    img["Unlabeled Images\n+ Text Prompts"] --> dino["Grounding DINO\n(FP16 Autocast)"]
    dino -->|"Cache + unload()"| sam2["SAM 2.1 Large\n(FP16 + Box Chunking)"]
    sam2 -->|"RLE Masks + unload()"| flt["Pseudo-Label Filter\n(Taxonomy + Empty Cap + NMS)"]
    flt --> e0["Student E0 / E2\n(YOLO11m-seg)"]
    e0 -->|"WBF Fusion + DINOv2 KD"| e3["Student E3\n(Feature KD + WBF)"]
    e3 --> trt["TensorRT FP16 (.engine)\n80-86 FPS on T4"]
```

- **16 GB VRAM Discipline:** Sequential teacher execution (`load → cache → unload → empty_cache`), automatic OOM batch halving, resumable `manifest.json`, and zero-copy `symlink` dataset staging.
- **Multi-Stage Distillation (`E3`):** Combines Round-1 **Weighted Boxes Fusion (WBF)** self-training, frozen **`DINOv2-small` (`280×280`) → `P4/P5` cosine feature alignment**, and batch confidence weighting.
- **Strict Evaluation:** Trained purely on unlabeled images; evaluated via `pycocotools` (`COCOeval`) against **Human Ground Truth** (`COCO JSON`, `Pascal VOC XML`, or `YOLO TXT`).

---

## 1. Benchmark: OV-COCO (17 Novel Classes — 5,000 `val2017` Images)

*Trained on unlabeled `train2017` (`0` human labels); evaluated on the full `val2017` Human Ground Truth on Tesla T4 (`imgsz=640`).*

| Model | Box mAP50 | Box mAP50-95 | Mask mAP50 | Mask mAP50-95 | FPS | Latency | Params | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Teacher** (`Grounding DINO + SAM2.1`) | **0.6547** | **0.5317** | **0.6473** | **0.4405** | 1.51 | 661.2 ms | 449.2M | 2,358 MB |
| **Student E0** (Filtered Baseline) | 0.2635 | 0.1753 | 0.2572 | 0.1490 | 24.36 | 41.1 ms | **22.4M** | 396 MB |
| **Student E2** (Confidence-Weighted) | 0.2872 | 0.1929 | 0.2864 | 0.1727 | 23.35 | 42.8 ms | **22.4M** | 396 MB |
| **Student E3** (**DINOv2 KD + WBF**) | **0.3809** | **0.2746** | **0.3792** | **0.2472** | 23.63 | 42.3 ms | **22.4M** | 396 MB |
| **Student E3 [TensorRT FP16]** | **0.3808** | **0.2746** | **0.3792** | **0.2473** | **80.78** | **12.4 ms** | — | **262 MB** |

- **53.5× Faster & 9.0× Less VRAM:** TensorRT FP16 reaches **80.78 FPS** (`12.4 ms`) with **zero `mAP50-95` drop** (`20.1×` fewer parameters than Teacher).
- **+65.9% Relative Mask mAP50-95 Gain:** `E3` boosts Box `mAP50` by **`+11.74` pts** (`0.2635 → 0.3809`) and Mask `mAP50-95` from `0.1490 → 0.2472` over `E0`.
- **Per-Class Error Breakdown (`E3`):**
  - **Strong (9/17 classes, 38%–68% AP50):** `cat` (65.5% / 68.1%), `airplane` (63.7% / 60.7%), `elephant` (59.3% / 61.1%), `bus` (57.8% / 58.4%), `cow` (47.2%), `keyboard` (46.8%), `skateboard` (46.3%), `dog` (40.6%), `umbrella` (38.5% / 43.7%).
  - **Tail Bottlenecks (4/17 classes, 9%–12% AP50):** Thin/tiny geometry (`knife` 9.0%, `scissors` 10.6% with only 36 GT instances) and semantic ambiguity (`snowboard` 10.2%, `cake` 11.6%). *The other 13 classes average **47.6% Box / 48.4% Mask AP50**.*

---

## 2. Out-of-COCO Domain Adaptation: Construction PPE (`0` Human Labels)

*Target classes (`helmet`, `safety_vest`) are completely absent from MS-COCO (`0%` off-the-shelf mAP). Evaluated on Human Ground Truth (`notebooks/04_zero_shot_domain_adaptation_ppe.ipynb`).*

| Model | Box mAP50 | Box mAP50-95 | FPS | Latency | Params | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`YOLO11m-seg` (COCO-80 Off-the-shelf)** | `0.0000` | `0.0000` | 17.98 | 55.6 ms | 22.4M | 434 MB |
| **Teacher** (`Grounding DINO + SAM2.1`) | **0.6274** | **0.4036** | 1.88 | 531.2 ms | 449.2M | 1,949 MB |
| **Student E0** (Baseline — **0 Labels**) | **0.5757** | **0.3420** | 17.72 | 56.4 ms | **22.4M** | 428 MB |
| **Student E3** (KD + WBF — **0 Labels**) | 0.5459 | 0.3168 | 17.51 | 57.1 ms | **22.4M** | 428 MB |
| **Student E3 [TensorRT FP16]** | 0.5456 | 0.3146 | **86.28** | **11.6 ms** | — | **268 MB** |

- **Zero-Shot Industrial Transfer:** Jumps from **`0.0%` → `57.6%` Box mAP50** (retaining **91.8%** of Teacher mAP50; **`68.4%` AP50** on `helmet`, **`40.8%`** on `safety_vest`) at **86.28 FPS**, while automatically generating **instance segmentation masks** on a bbox-only dataset.
- **`E3` vs `E0` Takeaway:** `E3` (`KD + WBF`) excels on broad multi-class benchmarks (`+11.7%` on 17-class COCO), whereas `E0` slightly outperforms `E3` (`0.5757` vs `0.5459`) on narrow 2-class scenes containing dense hard negatives (`NO-Hardhat` / `NO-Safety Vest` workers) where Round-1 WBF can introduce false positives.

---

## Project Structure & Quickstart

```text
├── configs/                  # dataset.yaml, prompts.yaml, filter.yaml, student.yaml & presets/
├── notebooks/                # 00_env -> 01_teacher -> 02_train -> 03_eval_trt -> 04_ppe_domain
├── src/                      # Modular package: teachers, data, distillation (KD/WBF), students, evaluation
└── tests/                    # 23 unit tests (pytest)
```

```bash
pip install -e ".[dev]"
pytest

# CLI workflow
ovd-distill --configs-dir configs annotate
ovd-distill --configs-dir configs prepare --mode e0_baseline
ovd-distill --configs-dir configs ablate
```

```python
from ultralytics import YOLO

model = YOLO("outputs/checkpoints/student_best_fp16.engine", task="segment")
model.predict("sample.jpg", imgsz=640, conf=0.25, device=0)[0].save("pred.jpg")
```

---

## Limitations & License

- **Fixed-Class Student:** Open-vocabulary prompting belongs to the Teacher; the distilled YOLO student predicts the fixed `canonical_classes` defined at distillation time, and its accuracy ceiling is bounded by Teacher recall/precision.
- **License:** Source code is **MIT**. Third-party weights/libraries follow their respective licenses (`transformers`/`SAM 2`/`Grounding DINO`: Apache 2.0; `ultralytics`: AGPL-3.0).
