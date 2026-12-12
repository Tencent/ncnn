# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np

from ncnn.model_zoo.yolov8 import YoloV8s


def test_single_class_nms():
    predictions = np.array(
        [
            [[0, 0, 8, 8, 0.9, 0.9], [0, 0, 8, 8, 0.8, 0.8]],
            [[2, 2, 6, 6, 0.1, 0.1], [0, 0, 8, 8, 0.2, 0.2]],
        ],
        dtype=np.float32,
    )
    first, second = YoloV8s.non_max_suppression(None, predictions, conf_thres=0.2)
    np.testing.assert_allclose(first, [[0, 0, 8, 8, 0.9, 0]])
    assert first.dtype == predictions.dtype
    assert second is None


def test_multi_class_nms_keeps_both_labels():
    predictions = np.array([[[0, 0, 8, 8, 0.9, 0.8, 0.9]]], dtype=np.float32)
    result = YoloV8s.non_max_suppression(None, predictions)[0]
    np.testing.assert_allclose(result[:, 4:], [[0.9, 1], [0.8, 0]])
