"""Kiểm thử thuật toán Weighted Boxes Fusion (WBF) cho Self-Training vòng 2."""

import numpy as np

from ovd_distill.distillation.wbf import weighted_boxes_fusion


def test_wbf_fuses_overlapping_boxes_and_keeps_distinct() -> None:
    # Model 0 (Teacher, weight=1.0) và Model 1 (Student, weight=0.6)
    boxes_list = [
        [[10.0, 10.0, 110.0, 110.0]],
        [[14.0, 12.0, 112.0, 108.0], [200.0, 200.0, 260.0, 260.0]],
    ]
    scores_list = [
        [0.80],
        [0.70, 0.90],
    ]
    labels_list = [
        [0],
        [0, 1],
    ]

    fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
        boxes_list,
        scores_list,
        labels_list,
        weights=[1.0, 0.6],
        iou_thr=0.55,
    )

    assert len(fused_boxes) == 2
    assert set(fused_labels.tolist()) == {0, 1}

    # Box lớp 0 phải là trung bình có trọng số (nằm giữa [10..110] và [14..112])
    cls0_box = fused_boxes[fused_labels == 0][0]
    assert 10.0 < cls0_box[0] < 14.0
    assert 108.0 < cls0_box[3] < 110.0

    # Điểm đồng thuận của lớp 0: (0.8*1.0 + 0.7*0.6) / 1.6 = 0.7625
    cls0_score = float(fused_scores[fused_labels == 0][0])
    assert np.isclose(cls0_score, (0.8 * 1.0 + 0.7 * 0.6) / 1.6, atol=1e-4)
